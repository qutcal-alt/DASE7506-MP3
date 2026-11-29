"""Prepare auditable Train-only supervision and a schema-disjoint inner split."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from transformers import AutoTokenizer

from mp3_sql.common import digest, load_bank, read_jsonl, write_json, write_jsonl
from scripts.model_pilot import make_messages

ROOT = Path(__file__).resolve().parents[1]
SEED = "mp3-lora-inner-schemas-v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis/model_data_v1")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite the inner split or training records")
    rows, _, folder = load_bank("train")
    gold = {r["id"]: r["gold_sql"] for r in read_jsonl(folder / "train_memory.jsonl")}
    source_path = ROOT / "experiments/train_probe_v1/predictions.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    assert source["split"] == "train" and source["bank_sha256"] == digest(folder / "train.jsonl")
    traces = {r["id"]: r for r in source["predictions"]}
    schemas = sorted({r["db_id"] for r in rows}, key=lambda db: hashlib.sha256((SEED + ":" + db).encode()).hexdigest())
    heldout = set(schemas[:24])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3-0.6B-c1899de", local_files_only=True, trust_remote_code=False)
    partitions = {"fit": [], "holdout": []}
    for row in rows:
        prediction = traces[row["id"]]
        trace = prediction["trace"]
        schema = next(e["observation"] for e in trace if e["tool"] == "schema")
        candidate = prediction["sql"]
        feedback = next(e["observation"] for e in trace if e["tool"] == "check" and e["sql"] == candidate)
        messages = make_messages(row, schema, candidate, feedback)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        target = gold[row["id"]] + tokenizer.eos_token
        record = {"id": row["id"], "db_id": row["db_id"], "messages": messages,
                  "prompt": prompt, "target": target,
                  "prompt_tokens": len(tokenizer.encode(prompt, add_special_tokens=False)),
                  "target_tokens": len(tokenizer.encode(target, add_special_tokens=False))}
        partitions["holdout" if row["db_id"] in heldout else "fit"].append(record)
    assert set(r["db_id"] for r in partitions["fit"]).isdisjoint(r["db_id"] for r in partitions["holdout"])
    assert {r["id"] for items in partitions.values() for r in items} == set(gold)
    summary = {"source_split": "train", "official_validation_used": False, "test_used": False,
               "split_seed": SEED, "base_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
               "supervision": "Original training Gold SQL, conditioned on actual cached-hint checks and schema tool feedback",
               "bank_sha256": digest(folder / "train.jsonl"), "memory_sha256": digest(folder / "train_memory.jsonl"),
               "probe_predictions_sha256": digest(source_path), "partitions": {}}
    for name, records in partitions.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, records)
        lengths = sorted(r["prompt_tokens"] + r["target_tokens"] for r in records)
        summary["partitions"][name] = {"n": len(records), "schemas": sorted({r["db_id"] for r in records}),
             "sha256": digest(path), "tokens_median": statistics.median(lengths),
             "tokens_p95": lengths[min(len(lengths) - 1, int(len(lengths) * .95))], "tokens_max": max(lengths),
             "over_2048_tokens": sum(x > 2048 for x in lengths), "over_4096_tokens": sum(x > 4096 for x in lengths),
             "total_tokens": sum(lengths)}
    write_json(output / "provenance.json", summary)
    print(json.dumps({name: {k: v for k, v in metadata.items() if k != "schemas"} for name, metadata in summary["partitions"].items()}, indent=2))


if __name__ == "__main__":
    main()
