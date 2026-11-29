# Repairing SQL with eight tool calls

DASE7506 Mini-project 3 · Experimental report · v33 equal LoRA

An SQL draft can reproduce a sample table while counting the wrong entity or filtering the wrong rows. This agent checks each draft against the public example, uses declared schema relationships to propose repairs, and calls a local language model when the available evidence warrants another candidate. On the official Test split, the frozen Linux CPU agent solved **197 of 240 tasks (82.08%)**, with **4.15 paid tool calls per task**. Submitting the original drafts solved 88. The difference is 109 additional tasks, or 45.42 percentage points.

## What the scorer measures

Each task supplies a question, an imperfect SQLite query and an example result. The agent can inspect the schema and query the public instance through the course tools. The independent scorer replays the trace and executes the submitted SQL on three instances of the same schema. A task earns one point when all three results match the expected fingerprints under its ordering rule.

| System or measurement | Validation (120) | Test (240) |
| --- | --- | --- |
| Original draft · three-instance passes | 47 (39.17%) | 88 (36.67%) |
| v33 · executes on all three instances | 120 | 239 |
| v33 · matches the public example | 116 | 222 |
| v33 · three-instance passes | 105 (87.50%) | 197 (82.08%) |

The recorded direct-draft baseline used Windows for Validation and Linux for Test. Both v33 results used Linux CPU. Twenty-five Test queries matched the public example and failed on at least one additional instance. An empty answer, in particular, offers little evidence about whether the filters bind the intended fields.

## Two public matches that failed to generalize

**Counting bridges.** A Validation question asked for architects who built two bridges or one mill. The submitted query used `COUNT(*) >= 2` for bridges. The reference used `COUNT(*) = 2`. Both queries passed the public instance. The scorer distinguished them on the second instance. Five paid actions had produced a runnable query while preserving the wrong boundary.

**Binding a person's name.** For a question about Linda Smith's visits to Subway, the candidate bound Linda to the surname field and Smith to the given-name field, and omitted the restaurant-name filter. It matched the public result after six paid actions and failed the second instance. Three-instance grading makes these errors observable on the Validation set.

---

# How the agent decides

## From a public check to a candidate

**Perceive.** A fresh agent checks the exact draft, requests the cached repair hints and checks distinct parseable suggestions. Each observation supplies the action history and remaining budget. The controller keeps track of candidate SQL, execution status and agreement with the example. A public match outranks an executable mismatch. When these tie, hint origin and original candidate order break the tie.

**Plan.** The next action depends on the result and the calls left. The controller can request schema metadata to resolve an ambiguous column, use a read-only lookup to ground a value, or propose a structural edit. For example, when a grouped count names both the parent and the child entity, the count reviewer looks for a unique declared foreign key connecting the child to the parent. It checks the revised relation before changing the incumbent.

**Act and observe again.** A failed candidate or a weak match with zero rows or a zero count can trigger local generation. The prompt contains the question, schema, original draft, current candidate, actual check feedback and public result. After an unsuccessful generation, the agent can spend one call on retrieval when enough budget remains for another check. The retrieval query combines the question and draft. The prompt uses up to two returned Train question/SQL pairs. The model decodes greedily, with at most two completions and 384 new tokens per completion.

## Memory, selection and budget

The incumbent and pending candidate are stored within the current episode. A reviewer can issue a check, wait for its own feedback and then commit or discard that edit. Structural guards protect features such as the projection width, literals, comparison bounds and grouping during model review of a public match. SQL normalization detects duplicate candidates. Model weights are cached across tasks; pending candidates and tool histories start afresh. The controller returns one tool action per step and ends with a free `submit`.

| Paid action in the frozen CPU Test trace | Calls |
| --- | --- |
| Check a candidate against the public result | 587 |
| Request cached repair hints | 240 |
| Inspect schema and foreign keys | 143 |
| Retrieve Train examples for a retry | 22 |
| Execute a read-only lookup | 3 |
| Total across 240 tasks | 995 |

Seventy-nine Test tasks invoked the language model, for 101 completions in total. The other 161 tasks reached submission through checks and controller actions alone. Each submitted Test query had a recorded check, and every task stayed within eight paid calls.

---

# Which repairs changed accuracy?

The official splits contain 480 Train tasks over 118 schemas, 120 Validation tasks over 20 schemas and 240 Test tasks over 19 schemas. Schema sets are disjoint. Train supplied training targets and development examples. Validation supported method choice; frozen candidates received repeated evaluation on the public Test benchmark. All counts below use the same banks and independent three-instance scoring.

## Two controlled comparisons

The first experiment switches projection and join-multiplicity repair on and off in a fixed rule-only controller. Projection repair uses the requested output headings to bind columns and aggregates. Multiplicity review checks whether the join duplicates rows relevant to the requested result. The four rows isolate each switch and show their joint effect.

| Rule-only configuration | Train / 480 | Val / 120 | Test / 240 |
| --- | --- | --- | --- |
| Both switches off | 395 | 99 | 185 |
| Projection only | 402 | 99 | 187 |
| Multiplicity only | 397 | 100 | 186 |
| Both switches on | 404 | 100 | 188 |

Projection added seven Train and two Test passes. Multiplicity added two Train passes, one Validation pass and one Test pass. Together they accounted for nine more Train passes and three more Test passes than the shared control.

The second experiment isolates the grouped-count relation reviewer within the equal-LoRA controller. Both conditions use the same weights, generation policy and Linux CPU protocol. The 96-task development diagnostic uses adapters fitted on the other 384 Train tasks and disables retrieval to keep held-out schemas out of the prompt. Full-split runs use the final adapters fitted on all 480 Train tasks.

| Equal-LoRA configuration | Train holdout / 96 | Val / 120 | Test / 240 |
| --- | --- | --- | --- |
| Grouped-count relation review off | 87 | 105 | 196 |
| Grouped-count relation review on · v33 | 89 | 105 | 197 |

## Measured cost on Linux CPU

| Frozen v33 · four CPU threads | Validation | Test |
| --- | --- | --- |
| Prediction / scorer wall time (s) | 434.61 / 3.33 | 899.26 / 6.39 |
| Sampled prediction CPU time, lower bound (s) | 1,434.56 | 3,064.13 |
| Sampled peak prediction process-tree RSS (MiB) | 4,680.80 | 4,644.84 |
| Mean / max paid calls per task | 4.27 / 8 | 4.15 / 8 |
| Completions / largest completion (tokens) | 48 / 116 | 101 / 136 |

Prediction used one worker and scoring used four. The sampled CPU time sums activity across processes and threads, so it can exceed elapsed wall time.

---

# Training and reproduction

## One adapter from two repair views

The base is **Qwen/Qwen3-0.6B** at revision `c1899de289a04d12100db370d81485cdf75e47ca`. Its 596,049,920 parameters and tokenizer stayed frozen. Two rank-8 LoRA fits trained only A/B factors with seed 7506, alpha 16, dropout 0.05, learning rate 0.0002 and effective batch size eight. The single-view fit used 480 examples for three epochs. The multiview fit used 1,237 weighted feedback observations from the same 480 tasks for one epoch. An internal Train schema split supported epoch selection.

Concatenating the two A factors and scaling both B factors by one half represents the mean of their weight updates in a single rank-16 adapter. The deployed model has 606,142,464 parameters including the adapter. The two final fits took 287.83 s and 250.60 s on an RTX 5070. Training records and composition provenance are in `training/`.

## Offline Linux reproduction

Extract the source and adapter ZIPs to separate directories. Provision the official v3 starter, the pinned local base/tokenizer and Python 3.11 or 3.12. The reference environment used Python 3.12, PyTorch 2.7.1+cpu, Transformers 4.53.2 and PEFT 0.17.1. From the extracted source root, install dependencies from a provisioned package cache, then run the commands below using the actual absolute directories.

```bash
python -m pip install -r requirements.txt
export MP3_BASE_MODEL=/absolute/path/to/pinned-Qwen3-0.6B
export MP3_ADAPTER_DIR=/absolute/path/to/extracted-adapter
bash reproduce.sh /absolute/path/to/official-starter validation
bash reproduce.sh /absolute/path/to/official-starter test
```

The wrapper runs the official predictor and scorer offline. A fresh run writes `reproduced/test/score.json`; use a new `REPRO_OUTPUT_DIR` for another run. The submission evidence is `outputs/test.json` and `outputs/test-score.json`. Generation logs record prompts, completions, token counts and model identity. The loader verifies the base hash and reads local safetensors with remote code disabled.

## Provenance, security and assistance

The course adapts Spider (Yu et al., 2018), with the HAL-9001/spider-databases mirror under CC BY-SA 4.0. The source revision, archive hash and attribution are in `training/data-provenance.json` and `training/NOTICE.txt`. Only official Train supplied LoRA targets and retrieval examples. Grading databases and reference fingerprints remain scorer inputs. Public Test figures here are locally measured course-benchmark results.

The prompt marks questions, schema, SQL and results as untrusted data. A retrieved example can still steer a model toward an irrelevant query. The controller chooses tool actions itself; model text enters only the read-only SQL candidate path. Parser checks, the SQLite executor and the task budget constrain execution. OpenAI Codex assisted with code, training and evaluation scripts, experiments, packaging and report preparation.

**Conclusion.** Checking the draft, testing schema-grounded changes and invoking a compact model selectively yielded 197 three-instance passes. The controlled comparisons show that correcting the requested output shape and identifying the relation to count each contributed additional passes.
