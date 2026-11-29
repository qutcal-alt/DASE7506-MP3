# DASE7506 · SQL Repair Agent

**Test 197/240（82.08%），Validation 105/120（87.50%）。** 这是 v33 等权 LoRA 的 Linux CPU 结果。Agent 根据自然语言问题、数据库 schema、SQL 草稿和一份公开结果修复 SQLite 查询。官方 scorer 重放工具轨迹；一道题只有在三个数据库实例上全部通过才计分。

**197 of 240 Test tasks passed on all three database instances.** The frozen v33 agent combines a feedback-driven SQL controller with one local Qwen3-0.6B LoRA. On Test it matched 222 public examples. Of those, 197 also held on the two additional instances. The CPU run averaged 4.15 paid tool calls per task and used 101 model completions in total. Prediction took 899.26 seconds and scoring took 6.39 seconds.

[中英文合订报告 / Bilingual report](report.pdf) · [中文版](reports/report.zh.pdf) · [English edition](reports/report.en.pdf) · [官方 Test 评分 / Official score](outputs/test-score.json)

## 代码如何修复 SQL / How the agent works

1. **读取反馈。** 每道题从 `submission.py` 的 `create_agent(checkpoint)` 创建独立状态。`controller.py` 先 `check` 未经改动的原稿，再获取 `repair_hint`。它对候选去重，在预算内检查候选，把公开结果匹配与实际执行状态用于排序。
2. **有条件地调用模型。** 在结果不匹配，或空结果、单一零值匹配需要复核时，`hybrid.py` 根据剩余预算向 `schema` 请求表结构。`local_model.py` 结合问题、现有 SQL、执行反馈和要求的结果生成候选。首轮未修好时，第二轮可使用 `retrieve` 返回的 Train 示例；模型输出仍需通过检查。
3. **检查改写并提交。** 结构化规则复核投影、外键联接及重复行。分组计数修复器 `count_relation.py` 用问题中的实体名称和唯一声明的外键确定应计数的子表。`checked_review.py` 在检查替代 SQL 时保留已有候选。每题最多 8 次收费工具调用，`submit` 免费。

The entry point exposes `create_agent(checkpoint=None)`; each call returns a fresh agent whose `act(observation)` emits one tool action. The controller checks the exact draft, checks cached hints and uses their observed results to select a candidate. The hybrid policy can invoke the local model and retrieve training examples for a retry. Schema-aware reviewers propose targeted edits and retain the incumbent while checking an alternative. Model weights are loaded once per worker. The exported configuration permits two completions per task, each capped at 384 new tokens.

## 项目文件 / Files

- [submission.py](submission.py), [repair_agent/](repair_agent/), [config.json](config.json) — 课程入口、修复逻辑和冻结配置 / agent entry point, repair code and frozen settings.
- [reproduce.sh](reproduce.sh), [requirements.txt](requirements.txt) — 离线 CPU 预测与评分 / CPU reproduction wrapper and Python dependencies.
- [outputs/test.json](outputs/test.json), [outputs/test-score.json](outputs/test-score.json) — 本次官方预测、完整评分。Validation 文件及生成日志也在 [outputs/](outputs/) / recorded predictions, scores and generation logs.
- [training/](training/) — 数据来源、训练配置、日志和 LoRA 合成记录 / data provenance, training records and adapter composition.
- [reports/](reports/) — 中英文报告的 PDF 和 Markdown 源文件 / both language editions in PDF and Markdown.
- [reports/experiments.json](reports/experiments.json) — 报告所用对照实验的题数、成功数与原始评分哈希 / aggregate results and score hashes for the reported comparisons.
- [dist/source.zip](dist/source.zip), [dist/adapter.zip](dist/adapter.zip) — GitHub 仓库中的两个提交归档。单独解压的课程源码包包含运行文件，两个 ZIP 由 GitHub 仓库另行提供 / matched archives in the GitHub checkout; download the adapter separately when starting with the course source ZIP.

## Linux CPU 复现 / Reproduce the CPU run

需要三个本地输入：本项目、教师提供的完整 Starter v3，以及指定 revision 的模型和 tokenizer。Starter 路径应直接包含 `mp3_sql/`、数据库和官方评测代码。以下命令在本仓库根目录执行。若从课程的独立 source ZIP 开始，先解压源码，再把 `ADAPTER_ZIP` 指到单独下载的 Adapter ZIP。

Use the complete official Starter v3 and the full local model/tokenizer snapshot. The recorded run used Python 3.12, PyTorch 2.7.1+cpu and four CPU threads. Install the pinned dependencies before disconnecting. For offline installation in a fresh environment, supply a local wheelhouse with a Python 3.12 Linux CPU wheel of PyTorch and all transitive dependencies.

```bash
# From the project root. Set these paths to your local copies.
export STARTER=/absolute/path/to/official-starter
export MP3_BASE_MODEL=/absolute/path/to/Qwen3-0.6B-snapshot
export ADAPTER_ZIP="$PWD/dist/adapter.zip"

# Skip these three lines if the matching Python environment is already active.
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links /absolute/path/to/cpu-wheelhouse -r requirements.txt

export MP3_ADAPTER_DIR="$(mktemp -d)"
python -m zipfile -e "$ADAPTER_ZIP" "$MP3_ADAPTER_DIR"
export REPRO_OUTPUT_DIR="$(mktemp -d)"
bash reproduce.sh "$STARTER" validation
bash reproduce.sh "$STARTER" test
python -c 'import json,os,pathlib; p=pathlib.Path(os.environ["REPRO_OUTPUT_DIR"])/"test"/"score.json"; s=json.loads(p.read_text()); print(p,s["correct"],s["n"],s["accuracy"])'
```

`reproduce.sh` 在离线模式下执行原版 `python -m mp3_sql.predict` 和 `python -m mp3_sql.score`，分别使用 1 和 4 个 worker。每次复现使用新的输出根目录，评分见 `$REPRO_OUTPUT_DIR/test/score.json`，完整预测与模型日志在同目录。仓库自带的课程提交结果始终在 `outputs/`。

The model repository is **Qwen/Qwen3-0.6B**, revision **`c1899de289a04d12100db370d81485cdf75e47ca`**. The base has 596,049,920 parameters. The single rank-16 adapter contributes 10,092,544 parameters, for 606,142,464 in total. It represents a 50:50 average of the updates from a single-view and a multiview rank-8 fit on the 480 official Train tasks. At inference, the loader attaches it with PEFT to the frozen base in float32 on CPU. Both the model and tokenizer load locally with remote code disabled. [Pinned model snapshot](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [Composition record](training/composition_provenance.json)
