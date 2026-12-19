# Build Your LLM

A self-hosted, no-code web app for fine-tuning LLMs, small language models (SLMs), vision-language models and image classifiers with **LoRA, QLoRA or full fine-tuning**. Training runs on **your own compute** (your Modal or RunPod account, or your own NVIDIA GPU), so your keys, data and model weights never pass through anyone else.

> **Status: M0–M3 done** (M3 vision: checked on CPU so far). M2 added a side-by-side base-vs-fine-tuned playground, merged-model export and push to your own Hugging Face repo. M3 adds **image classification** (folders of images → a classifier, with accuracy, F1 and a confusion matrix) and **vision-language fine-tuning** (image + question → answer, e.g. SmolVLM, Qwen2-VL), each with a try-an-image playground. **RunPod** is planned for the next version (v1.1).
> The training engine works on CPU and on Modal GPUs (QLoRA verified on a T4). The web app runs locally: upload → validate → pre-flight memory/cost check with approval → live training → download. Docker packaging is written but not yet tested. See [SPEC.md](SPEC.md).

## Quickstart: the web app

```bash
cd web && npm install && npm run build && cd ..     # build the UI once
cd server && uv sync && uv run byollm up            # -> http://localhost:3000
```

Or, once tested: `docker compose up` (published on 127.0.0.1 only).

**Before any run, the app checks whether the job fits.** It estimates GPU memory (weights, optimizer, activations, logits), time and cost for every GPU, and if the job won't fit it offers one-click fixes: QLoRA, smaller batches, shorter sequences, or the cheapest GPU it fits on. Cloud runs only start after you approve the exact GPU and estimated cost. Changing any setting clears the approval.

- **What data can I use?** See [docs/data-formats.md](docs/data-formats.md).
- **How is it built?** See [SPEC.md](SPEC.md).

## Quickstart: the trainer (M0)

You don't need a GPU. LoRA on a tiny model runs on any laptop CPU.

```bash
cd trainer
uv sync --extra dev                       # CPU PyTorch on Windows/macOS

# 1. Check a dataset (free, no model download)
uv run byollm-trainer validate --data examples/nl2mongo_chat.jsonl

# 2. Train LoRA on CPU (~1 min, SmolLM2-135M); events stream to stdout as JSON Lines
uv run byollm-trainer train --spec examples/job.cpu.json
#    -> runs/demo_cpu_lora/adapter, summary.json, data_report.json

# 3. Run the tests (80 tests, ~3 min: a few train tiny text and vision models on CPU)
uv run pytest -q
```

### Image tasks (M3)

```bash
uv run python examples/_make_vision_examples.py      # makes shapes_cls.zip and shapes_vlm.zip
```

Upload either zip in **Datasets**, then **Fine-tune with this**: the form switches to the right task and models.
On a laptop CPU, DINOv2-small reached 100% on the held-out shapes in under 2 minutes; SmolVLM-256M runs at about 30 s per step.
See [docs/data-formats.md](docs/data-formats.md) §2–3 for the zip layouts.

### Training on your own Modal account (QLoRA on a GPU)

```bash
uv sync --extra dev --extra modal
uv run modal token new                    # one-time: signs this machine in to YOUR Modal account
uv run byollm-trainer modal --spec examples/job.modal.json   # Qwen2.5-0.5B, QLoRA, T4 GPU
```

### Training on your own RunPod account (next version, v1.1: experimental)

Built and tested against a simulated pod, but not yet verified on real RunPod, so it is hidden in the web app. To try it anyway, start the app with `BYOLLM_EXPERIMENTAL_RUNPOD=1`, or use the CLI:

```bash
export RUNPOD_API_KEY=...                  # or save it in the web app's Settings
uv run byollm-trainer runpod --spec examples/job.runpod.json   # Qwen2.5-0.5B, QLoRA, RTX A5000
```

The app creates a `python:3.11-slim` pod, installs the same package versions you tested locally, uploads the trainer and your data over RunPod's HTTPS proxy (with a per-run secret), streams events back, downloads the results, and **always terminates the pod**. As a second safety net, every pod is created with a `stopAt` deadline so RunPod stops it even if your machine goes offline. Your RunPod key never leaves your machine.

The dataset is checked locally first, uploaded to a `byollm` Volume in your Modal workspace, and trained there. Events stream back live, and the adapter is downloaded to `runs/demo_modal_qlora/`. Set `HF_TOKEN` to use gated models such as Llama.

## Repository layout

```
trainer/   byollm-trainer: JobSpec -> events + adapter; pre-flight estimator (M0, done)
server/    FastAPI app: datasets, plans, jobs, live events (M1)
web/       React UI (M1); demo mode in M4
docker/    app image; docker-compose.yml at the root
docs/      data formats and guides
SPEC.md    architecture, deployment modes, milestones
```

## License

Apache-2.0
