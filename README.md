# Build Your LLM

A self-hosted, no-code web app for fine-tuning LLMs, small language models, vision-language models and image classifiers with **LoRA, QLoRA or full fine-tuning**. Training runs on **your own compute** (your Modal account, or this machine), so your keys, data and model weights never pass through anyone else.

**[Live demo →](https://mohamed-13.github.io/build-your-llm/)** The real UI, replaying runs recorded on a real install (training is disabled there).

[![ci](https://github.com/mohamed-13/build-your-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamed-13/build-your-llm/actions/workflows/ci.yml)

What it does, end to end:

1. **Upload data** (chat / instruction / prompt-completion text, a zip of class folders, or images with questions and answers). It is validated for free before anything runs.
2. **Pick a model, method and GPU.** A **pre-flight check** estimates GPU memory, time and cost for every GPU *before* anything is rented. If a job won't fit, it offers one-click fixes (QLoRA, smaller batches, shorter rows, or the cheapest GPU it fits on). Cloud runs start only after you approve the exact GPU and estimated cost.
3. **Watch it train** live (loss chart, eval metrics, logs), in your Modal account or on this machine.
4. **Try it**: base vs fine-tuned side by side on held-out examples (text chat, image classification, image Q&A).
5. **Export**: download the adapter, merge it into a standalone model, or push it to your own (private) Hugging Face repo with an auto-written model card.

> **Status: M0–M4 done.** Verified on CPU and on Modal GPUs (T4 for text QLoRA, vision-language QLoRA and image classification; A10G for the benchmark). RunPod is built but held for v1.1. Docker packaging is written but untested. See [SPEC.md](SPEC.md).

| A QLoRA run on a Modal T4: live loss, measured vs planned memory, base vs fine-tuned | An image classifier: confusion matrix and a playground |
|---|---|
| ![Run page](docs/img/run-modal-t4.png) | ![Image classifier](docs/img/run-image-classifier.png) |

## Benchmark: full fine-tuning vs LoRA vs QLoRA

Qwen2.5-1.5B-Instruct, text-to-SQL ([b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context), 2,000 train rows, 200 held out), Modal A10G (24 GB), measured with this app's own training code. Accuracy is exact-match SQL on the 200 held-out questions.

**Same settings for every method** (150 steps, batch 8, gradient checkpointing on):

| Method | Peak GPU memory | Training time | Exact-match SQL | Trainable params |
|---|---|---|---|---|
| Full fine-tune | 15.46 GB | 66 s | 67.0% | 100% |
| LoRA (r=16) | 6.71 GB (**−57%**) | 62 s (−6%) | 63.5% | 1.18% |
| QLoRA (4-bit) | 5.73 GB (**−63%**) | 85 s (+28%) | 66.0% | 1.18% |

**Same 1,200 training rows, each method at its fastest settings that fit** (no gradient checkpointing; largest batch that fit):

| Method | Settings | Peak GPU memory | Training time | Throughput | Exact-match SQL |
|---|---|---|---|---|---|
| Full fine-tune | batch 8 | 17.33 GB | 58 s | 2,110 tok/s | 67.0% |
| LoRA | batch 16 | 22.49 GB | 46 s (**−20%**) | 2,631 tok/s (+25%) | 65.0% |
| QLoRA | batch 8 | 14.76 GB | 63 s (+10%) | 1,926 tok/s | 66.0% |

Takeaways: LoRA and QLoRA cut training memory by **57–63%** with accuracy within 1–4 points of full fine-tuning. At equal settings they are not much faster (all three still run the full forward and backward pass). LoRA becomes **~20% faster** when its memory savings go into a bigger batch. QLoRA trades speed for the smallest footprint.

![Benchmark page](docs/img/benchmark.png)

The pre-flight estimate was within 7% for full fine-tuning and every checkpointed run. With checkpointing off, the LoRA runs used far more memory than predicted, because PEFT's LoRA dropout keeps a copy of every adapted layer's input. The estimator is now calibrated on these runs (within 14% on all seven measured runs). The Benchmark page in the app shows both predictions.

Reproduce it on your own Modal account (about $0.25):

```bash
uv run --project trainer python bench/run_benchmark.py --gpu A10G          # main comparison
uv run --project trainer python bench/run_benchmark.py --gpu A10G --best   # fastest settings that fit
```

## Quickstart: the web app

```bash
cd web && npm install && npm run build && cd ..     # build the UI once
cd server && uv sync && uv run byollm up            # -> http://localhost:3000
```

Docker (`docker compose up`, published on 127.0.0.1 only) is written but not yet tested.

Changing any setting clears a cloud-run approval: you always approve exactly what will run.

- **What data can I use?** See [docs/data-formats.md](docs/data-formats.md).
- **How is it built?** See [SPEC.md](SPEC.md).

## Quickstart: the trainer CLI

You don't need a GPU. LoRA on a tiny model runs on any laptop CPU.

```bash
cd trainer
uv sync --extra dev                       # CPU PyTorch on Windows/macOS

# 1. Check a dataset (free, no model download)
uv run byollm-trainer validate --data examples/nl2mongo_chat.jsonl

# 2. Train LoRA on CPU (~1 min, SmolLM2-135M); events stream to stdout as JSON Lines
uv run byollm-trainer train --spec examples/job.cpu.json
#    -> runs/demo_cpu_lora/adapter, summary.json, data_report.json

# 3. Run the tests (~3 min: a few train tiny text and vision models on CPU)
uv run pytest -q
```

### Image tasks

```bash
uv run python examples/_make_vision_examples.py      # makes shapes_cls.zip and shapes_vlm.zip
```

Upload either zip in **Data**, then **Train a model with this**: the form switches to the right task and models.
On a laptop CPU, DINOv2-small reached 100% on the held-out shapes in under 2 minutes; SmolVLM-256M runs at about 30 s per step.
See [docs/data-formats.md](docs/data-formats.md) §2–3 for the zip layouts.

### Training on your own Modal account (QLoRA on a GPU)

```bash
uv sync --extra dev --extra modal
uv run modal token new                    # one-time: signs this machine in to YOUR Modal account
uv run byollm-trainer modal --spec examples/job.modal.json   # Qwen2.5-0.5B, QLoRA, T4 GPU
```

The dataset is checked locally first, uploaded to a `byollm` Volume in your Modal workspace, and trained there. Events stream back live, and the adapter is downloaded to `runs/demo_modal_qlora/`. Set `HF_TOKEN` to use gated models such as Llama.

Vision on Modal: `examples/job.modal.vlm.json` (SmolVLM, QLoRA) and `examples/job.modal.cls.json` (DINOv2), both checked on a T4.

### Training on your own RunPod account (next version, v1.1: experimental)

Built and tested against a simulated pod, but not yet verified on real RunPod, so it is hidden in the web app. To try it anyway, start the app with `BYOLLM_EXPERIMENTAL_RUNPOD=1`, or use the CLI:

```bash
export RUNPOD_API_KEY=...                  # or save it in the web app's Settings
uv run byollm-trainer runpod --spec examples/job.runpod.json   # Qwen2.5-0.5B, QLoRA, RTX A5000
```

The app creates a `python:3.11-slim` pod, installs the same package versions you tested locally, uploads the trainer and your data over RunPod's HTTPS proxy (with a per-run secret), streams events back, downloads the results, and **always terminates the pod**. As a second safety net, every pod is created with a `stopAt` deadline so RunPod stops it even if your machine goes offline. Your RunPod key never leaves your machine.


## Repository layout

```
trainer/   byollm-trainer: JobSpec -> events + adapter; data checks; pre-flight estimator; Modal runner
server/    FastAPI app: datasets, plans, jobs, live events, playgrounds, export
web/       React UI; `npm run build:demo` builds the static demo (web/scripts/record_demo.py records it)
bench/     full vs LoRA vs QLoRA benchmark (results in bench/results/)
docker/    app image; docker-compose.yml at the root
docs/      data formats
SPEC.md    architecture, deployment modes, milestones
```

## License

Apache-2.0
