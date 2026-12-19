**Qwen/Qwen2.5-1.5B-Instruct on a Modal A10G**: 150 steps, batch 8, 256-token rows, gradient checkpointing on for all, text-to-SQL ([b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context), 2,000 train / 200 held out). Measured 2026-12-19.

| Method | Peak GPU memory | Training time | Throughput | Eval loss | Exact-match SQL | Trainable params | Estimator said |
|---|---|---|---|---|---|---|---|
| Full | 15.46 GB | 66 s | 1,848 tok/s | 0.0588 | 67.0% | 100.00% | ~15.36 GB |
| LORA | 6.71 GB (-57%) | 62 s (-6%) | 1,972 tok/s | 0.0614 | 63.5% | 1.18% | ~7.01 GB |
| QLORA | 5.73 GB (-63%) | 85 s (+28%) | 1,440 tok/s | 0.0657 | 66.0% | 1.18% | ~5.21 GB |

Percentages compare with full fine-tuning. Memory is PyTorch's peak allocated memory during training; time is the training loop only (no model download or container start). Full fine-tuning keeps 16-bit (bf16) weights and optimizer state, as the app does by default, which is what lets it fit on a 24 GB GPU.
