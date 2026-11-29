"""Represent an equal average of two Train-only LoRA deltas as one LoRA.

No base weights are read or merged. Concatenating A and scaled B factors gives
exactly the weighted sum of delta W, unlike averaging the A and B separately.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil

import torch
from safetensors.torch import load_file, save_file

from mp3_sql.common import digest, write_json

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7506)
    assert not args.output.exists(), "Never overwrite adapters"
    configs = [json.loads((p / "adapter_config.json").read_text(encoding="utf-8")) for p in (args.left, args.right)]
    for config in configs:
        assert config["base_model_name_or_path"] == "Qwen/Qwen3-0.6B" and config["revision"] == REVISION
        assert config["peft_type"] == "LORA" and config["bias"] == "none"
        assert not any(config.get(k) for k in ("modules_to_save", "rank_pattern", "alpha_pattern", "use_dora", "use_rslora", "lora_bias", "fan_in_fan_out"))
    left_config, right_config = map(copy.deepcopy, configs)
    left_config["target_modules"] = sorted(left_config["target_modules"])
    right_config["target_modules"] = sorted(right_config["target_modules"])
    assert left_config == right_config, "This experiment fixes all source adapter settings"
    sources = [load_file(str(p / "adapter_model.safetensors"), device="cpu") for p in (args.left, args.right)]
    assert sources[0].keys() == sources[1].keys()
    assert all(".lora_A." in k or ".lora_B." in k for k in sources[0])
    combined, errors = {}, []
    scale = configs[0]["lora_alpha"] / configs[0]["r"]
    for key in sorted(sources[0]):
        a, b = sources[0][key].float(), sources[1][key].float()
        assert a.shape == b.shape
        axis = 0 if ".lora_A." in key else 1
        assert a.shape[axis] == configs[0]["r"]
        combined[key] = torch.cat([a, b], dim=axis).contiguous()
        if axis == 1:
            combined[key] *= 0.5
    for a_key in sorted(k for k in combined if ".lora_A." in k):
        b_key = a_key.replace(".lora_A.", ".lora_B.")
        # Compare the actual linear operators on multiple random input vectors.
        x = torch.randn(combined[a_key].shape[1], 4)
        expected = sum(scale * 0.5 * (s[b_key].float() @ (s[a_key].float() @ x)) for s in sources)
        actual = scale * combined[b_key] @ (combined[a_key] @ x)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6)
        errors.append((actual - expected).abs().max().item())
    output_config = copy.deepcopy(configs[0])
    output_config["r"] *= 2
    output_config["lora_alpha"] *= 2
    parameters = sum(t.numel() for t in combined.values())
    assert parameters + 596049920 <= 1_000_000_000
    args.output.mkdir(parents=True)
    save_file(combined, str(args.output / "adapter_model.safetensors"), metadata={"format": "pt"})
    write_json(args.output / "adapter_config.json", output_config)
    provenance = {
        "method": "Equal delta-W average via concatenated A and half-scaled B; no base merge",
        "weights": [0.5, 0.5], "selection": "Fixed equal weights before new Validation/Test evaluation",
        "training_scope": "Both source adapters trained on the official 480 Train tasks only",
        "source_adapters": [{"path": str(p), "adapter_sha256": digest(p / "adapter_model.safetensors"),
                             "config_sha256": digest(p / "adapter_config.json"),
                             "training_config_sha256": digest(p.parent / "training_config.json"),
                             "training_summary_sha256": digest(p.parent / "summary.json")} for p in (args.left, args.right)],
        "rank": output_config["r"], "lora_parameters": parameters,
        "actual_parameters": 596049920 + parameters, "matrix_pairs_checked": len(errors),
        "max_absolute_linear_operator_error": max(errors),
        "adapter_bytes": (args.output / "adapter_model.safetensors").stat().st_size,
        "adapter_sha256": digest(args.output / "adapter_model.safetensors"),
        "script_sha256": digest(Path(__file__))}
    write_json(args.output.parent / "composition_provenance.json", provenance)
    shutil.copy2(__file__, args.output.parent / "composition_script.py")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
