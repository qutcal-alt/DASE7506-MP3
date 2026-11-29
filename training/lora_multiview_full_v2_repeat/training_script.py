"""Train approved LoRA A/B matrices; optionally refit all Train at fixed settings."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from mp3_sql.common import digest, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--refit-all-train", action="store_true")
    parser.add_argument("--selection-run", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "analysis/model_data_v1")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite a training run")
    assert torch.cuda.is_available() and args.epochs > 0 and args.rank > 0
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(4)
    torch.manual_seed(7506)
    random.seed(7506)
    model_dir = ROOT / "models/Qwen3-0.6B-c1899de"
    identity = json.loads((model_dir / "download_manifest.json").read_text(encoding="utf-8"))
    assert identity["revision"] == REVISION and identity["repo"] == "Qwen/Qwen3-0.6B"
    assert digest(model_dir / "model.safetensors") == identity["files"]["model.safetensors"]["sha256"]
    data = args.data_dir.resolve()
    provenance = json.loads((data / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["source_split"] == "train" and not provenance["official_validation_used"] and not provenance["test_used"]
    for partition in ("fit", "holdout"):
        assert digest(data / f"{partition}.jsonl") == provenance["partitions"][partition]["sha256"]
    fit, holdout = read_jsonl(data / "fit.jsonl"), read_jsonl(data / "holdout.jsonl")
    assert {r["db_id"] for r in fit}.isdisjoint(r["db_id"] for r in holdout)
    selection = None
    if args.refit_all_train:
        if args.selection_run is None:
            raise ValueError("A full-Train refit requires a completed inner-holdout selection run")
        previous = json.loads((args.selection_run / "training_config.json").read_text(encoding="utf-8"))
        selected = json.loads((args.selection_run / "summary.json").read_text(encoding="utf-8"))
        assert not previous["validation_test_used"] and previous["holdout_n"] > 0
        assert args.epochs == selected["best_epoch_by_inner_holdout_nll"]
        assert args.rank == previous["rank"] and args.learning_rate == previous["learning_rate"]
        selection = {"run": str(args.selection_run), "epoch": args.epochs,
                     "training_config_sha256": digest(args.selection_run / "training_config.json"),
                     "summary_sha256": digest(args.selection_run / "summary.json")}
        if "all_train" in provenance["partitions"]:
            assert digest(data / "all_train.jsonl") == provenance["partitions"]["all_train"]["sha256"]
            fit = read_jsonl(data / "all_train.jsonl")
        else:
            fit = fit + holdout
        holdout = []
        assert len(fit) >= 480 and len({r["id"] for r in fit}) == 480
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
               use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    base_count = sum(p.numel() for p in base.parameters())
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, lora)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".lora_A." in name or ".lora_B." in name for name, _ in trainable)
    trainable_count = sum(p.numel() for _, p in trainable)
    assert base_count + trainable_count <= 1_000_000_000
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def encode(record):
        prefix = tokenizer.encode(record["prompt"], add_special_tokens=False)
        target = tokenizer.encode(record["target"], add_special_tokens=False)
        assert len(prefix) + len(target) <= 2048
        return prefix + target, [-100] * len(prefix) + target

    fit_data, holdout_data = list(map(encode, fit)), list(map(encode, holdout))
    batch_size, accumulation = 2, 4

    def batch(items):
        width = max(len(ids) for ids, _ in items)
        ids = [ids + [tokenizer.eos_token_id] * (width - len(ids)) for ids, _ in items]
        labels = [labels + [-100] * (width - len(labels)) for _, labels in items]
        masks = [[1] * len(tokens) + [0] * (width - len(tokens)) for tokens, _ in items]
        return {"input_ids": torch.tensor(ids, device="cuda"),
                "labels": torch.tensor(labels, device="cuda"),
                "attention_mask": torch.tensor(masks, device="cuda")}

    def evaluate():
        if not holdout_data:
            return None
        model.eval()
        total, tokens = 0., 0
        with torch.inference_mode():
            for index in range(0, len(holdout_data), batch_size):
                values = batch(holdout_data[index:index + batch_size])
                count = (values["labels"][:, 1:] != -100).sum().item()
                loss = model(**values).loss.item()
                total += loss * count
                tokens += count
        return total / tokens

    settings = {"repo": "Qwen/Qwen3-0.6B", "base_revision": REVISION,
                "base_weight_sha256": identity["files"]["model.safetensors"]["sha256"],
                "actual_base_parameters": base_count, "trainable_lora_parameters": trainable_count,
                "seed": 7506, "rank": args.rank, "alpha": 2 * args.rank, "dropout": .05,
                "epochs": args.epochs, "learning_rate": args.learning_rate, "batch_size": batch_size,
                "gradient_accumulation": accumulation, "dtype": "bfloat16", "max_sequence_tokens": 2048,
                "fit_n": len(fit), "holdout_n": len(holdout), "data_provenance": provenance,
                "fit_unique_tasks": len({r["id"] for r in fit}), "holdout_unique_tasks": len({r["id"] for r in holdout}),
                "trainable_names": [name for name, _ in trainable], "script_sha256": digest(Path(__file__)),
                "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                "validation_test_used": False, "checkpoints": "unmerged adapter safetensors only; no optimizer pickle"}
    settings["refit_all_train"] = args.refit_all_train
    settings["fixed_settings_source"] = selection
    write_json(output / "training_config.json", settings)
    (output / "training_script.py").write_bytes(Path(__file__).read_bytes())
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=args.learning_rate, weight_decay=.01)
    updates_per_epoch = math.ceil(math.ceil(len(fit_data) / batch_size) / accumulation)
    total_updates = updates_per_epoch * args.epochs
    warmup = max(1, round(total_updates * .05))
    update = 0
    baseline_loss = evaluate()
    history = [{"epoch": 0, "holdout_target_token_nll": baseline_loss}]
    write_json(output / "history.json", history)
    print(json.dumps(history[-1]), flush=True)
    best = (float("inf"), None)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = list(range(len(fit_data)))
        random.Random(7506 + epoch).shuffle(indices)
        batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
        optimizer.zero_grad(set_to_none=True)
        losses = []
        epoch_started = time.perf_counter()
        for number, selected in enumerate(batches, 1):
            values = batch([fit_data[i] for i in selected])
            loss = model(**values).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            losses.append(loss.item())
            (loss / accumulation).backward()
            if number % accumulation == 0 or number == len(batches):
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0, error_if_nonfinite=True)
                update += 1
                factor = min(update / warmup, max(0., (total_updates - update + 1) / max(1, total_updates - warmup)))
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * factor
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if number % 32 == 0:
                print(json.dumps({"epoch": epoch, "batch": number, "batches": len(batches),
                                  "mean_batch_loss": sum(losses) / len(losses),
                                  "elapsed_seconds": round(time.perf_counter() - epoch_started, 1)}), flush=True)
        assert all(p.grad is None for _, p in model.named_parameters() if not p.requires_grad)
        validation_loss = evaluate()
        adapter = output / f"epoch_{epoch}"
        model.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3-0.6B"
        model.peft_config["default"].revision = REVISION
        model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
        assert (adapter / "adapter_model.safetensors").is_file() and not list(adapter.glob("*.bin"))
        entry = {"epoch": epoch, "mean_train_batch_loss": sum(losses) / len(losses),
                 "holdout_target_token_nll": validation_loss, "epoch_seconds": time.perf_counter() - epoch_started,
                 "adapter_sha256": digest(adapter / "adapter_model.safetensors")}
        history.append(entry)
        write_json(output / "history.json", history)
        if validation_loss is not None and validation_loss < best[0]:
            best = validation_loss, epoch
        print(json.dumps(entry), flush=True)
    result = {"best_epoch_by_inner_holdout_nll": best[1], "best_holdout_nll": best[0] if holdout else None,
              "selected_epoch": args.epochs if args.refit_all_train else best[1],
              "checkpoint_selection": "Fixed final epoch from prior Train-only internal selection" if args.refit_all_train else "Minimum inner-holdout target-token NLL",
              "base_holdout_nll": baseline_loss, "training_seconds": time.perf_counter() - started,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "optimizer_updates": update, "base_parameters_frozen": True,
              "only_lora_AB_trained": True, "note": "NLL improvement is not execution accuracy; requires controlled generation and official evaluation."}
    write_json(output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
