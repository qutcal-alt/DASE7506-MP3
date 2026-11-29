# Training records for the released adapter

The inference entry point uses the single rank-16 adapter supplied in the separate ZIP. The two fits below are its inputs. The per-task supervision comes from official Train tasks, with an internal schema-held-out split of 384 fit tasks and 96 held-out tasks used during development.

| Record | Role in the final model |
| --- | --- |
| `lora_full_v1/` | Single-view rank-8 fit on all 480 Train tasks, three epochs |
| `lora_multiview_full_v2_repeat/` | Multiview rank-8 fit on 1,237 weighted examples from the same 480 tasks, one epoch |
| `epoch-selection/` | Internal training configurations, histories and summaries referenced by the full fits |
| `composition_script.py`, `composition_provenance.json` | Equal-weight combination of the two LoRA updates; source and exported weight hashes |
| `*-provenance.json`, `NOTICE.txt` | Training views, splits, input hashes and attribution |

The preparation and training scripts are archived snapshots from the development workspace. Paths to Train probe traces in those scripts identify the inputs recorded in the provenance files. To reproduce the submitted score with the published adapter, follow the inference commands in the project README.

本目录用于核查最终 Adapter 的训练与合成过程。两组 rank-8 训练及其内部选轮记录共同解释了这一个 rank-16 Adapter 的来源。复现课程评分直接加载随包提供的 Adapter，命令见项目 README。
