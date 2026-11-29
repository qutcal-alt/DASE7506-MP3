"""Train-only candidate views with genuine tool feedback and fixed schema holdout."""
import argparse
import json
from pathlib import Path
import statistics
import sys

from transformers import AutoTokenizer
from mp3_sql.common import digest, load_bank, read_jsonl, write_json, write_jsonl
from scripts.model_pilot import make_messages

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
from repair_agent.candidates import sql_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis/model_data_multiview_v2")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    rows, _, folder = load_bank("train")
    gold = {r["id"]: r["gold_sql"] for r in read_jsonl(folder / "train_memory.jsonl")}
    original = json.loads((ROOT / "analysis/model_data_v1/provenance.json").read_text(encoding="utf-8"))
    heldout_schemas = set(original["partitions"]["holdout"]["schemas"])
    traces = {r["id"]: [] for r in rows}
    schema = {}
    sources = {}
    for run in ("train_probe_v1", "train_schema_v31"):
        path = ROOT / "experiments" / run / "predictions.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["split"] == "train" and doc["bank_sha256"] == digest(folder / "train.jsonl")
        sources[run] = digest(path)
        for item in doc["predictions"]:
            traces[item["id"]].extend(e for e in item["trace"] if e["tool"] == "check")
            for event in item["trace"]:
                if event["tool"] == "schema":
                    schema[item["id"]] = event["observation"]
    correctness = {}
    for ordinal in range(5):
        run = ROOT / "experiments" / f"train_candidate_probe_{ordinal}"
        predictions = json.loads((run / "predictions.json").read_text(encoding="utf-8"))
        score = json.loads((run / "score.json").read_text(encoding="utf-8"))
        assert score["split"] == predictions["split"] == "train"
        assert score["predictions_sha256"] == digest(run / "predictions.json")
        sources[run.name + "/score"] = digest(run / "score.json")
        for pred, grade in zip(predictions["predictions"], score["per_question"]):
            assert pred["id"] == grade["id"]
            correctness[(pred["id"], sql_key(pred["sql"]))] = grade["passed"]
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3-0.6B-c1899de", local_files_only=True, trust_remote_code=False)
    fit, all_train, skipped = [], [], []
    weighted = 0
    for row in rows:
        seen = set()
        for event in traces[row["id"]]:
            key = sql_key(event["sql"]) or event["sql"]
            if key in seen:
                continue
            seen.add(key)
            messages = make_messages(row, schema[row["id"]], event["sql"], event["observation"])
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            target = gold[row["id"]] + tokenizer.eos_token
            record = {"id": row["id"], "db_id": row["db_id"], "view": len(seen), "messages": messages,
                      "prompt": prompt, "target": target,
                      "prompt_tokens": len(tokenizer.encode(prompt, add_special_tokens=False)),
                      "target_tokens": len(tokenizer.encode(target, add_special_tokens=False))}
            if record["prompt_tokens"] + record["target_tokens"] > 2048:
                skipped.append({"id": row["id"], "view": len(seen), "tokens": record["prompt_tokens"] + record["target_tokens"]})
                continue
            misleading = event["observation"].get("matches_example") and correctness.get((row["id"], sql_key(event["sql"]))) is False
            repetitions = 2 if misleading else 1
            weighted += int(bool(misleading))
            for repeat in range(repetitions):
                item = {**record, "repeat": repeat, "public_false_positive_upsampled": bool(misleading)}
                all_train.append(item)
                if row["db_id"] not in heldout_schemas:
                    fit.append(item)
    holdout = read_jsonl(ROOT / "analysis/model_data_v1/holdout.jsonl")
    assert len({r["id"] for r in all_train}) == 480
    assert {r["db_id"] for r in fit}.isdisjoint(r["db_id"] for r in holdout)
    provenance = {"source_split": "train", "official_validation_used": False, "test_used": False,
        "base_revision": original["base_revision"], "split_seed": original["split_seed"],
        "bank_sha256": digest(folder / "train.jsonl"), "memory_sha256": digest(folder / "train_memory.jsonl"),
        "source_trace_and_label_sha256": sources,
        "supervision": "Original Train Gold; genuine original/hint/AST check views; Train public false positives repeated twice",
        "holdout_policy": "Same 96 tasks / 24 schemas and prompts as v1; no augmented heldout view enters inner fitting",
        "upsampled_views": weighted, "skipped_overlong_views": skipped, "partitions": {}}
    for name, records in (("fit", fit), ("holdout", holdout), ("all_train", all_train)):
        path = output / f"{name}.jsonl"
        write_jsonl(path, records)
        lengths = sorted(r["prompt_tokens"] + r["target_tokens"] for r in records)
        provenance["partitions"][name] = {"n": len(records), "unique_tasks": len({r["id"] for r in records}),
            "schemas": sorted({r["db_id"] for r in records}), "sha256": digest(path),
            "tokens_median": statistics.median(lengths), "tokens_max": max(lengths), "total_tokens": sum(lengths)}
    write_json(output / "provenance.json", provenance)
    print(json.dumps({"upsampled_views": weighted, "skipped": len(skipped),
                     "partitions": {k: {n: v for n, v in item.items() if n != "schemas"} for k, item in provenance["partitions"].items()}}, indent=2))


if __name__ == "__main__":
    main()
