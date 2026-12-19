# Build Your LLM: Spec

**Status:** Draft v0.1 · 2026-12-18
**One-liner:** A self-hosted, no-code web app for fine-tuning LLMs, small language models (SLMs), vision-language models and image classifiers with LoRA / QLoRA / full fine-tuning. Training runs on the **user's own compute** (Modal, RunPod, or their own GPU), so their keys, data and model weights never pass through us.

---

## 1. Goals and non-goals

### Goals
1. **No code.** Everything from dataset to deployed model happens in the web app: upload data, pick a model, train, compare, export.
2. **Bring your own compute.** Users connect their own Modal or RunPod account, or their own NVIDIA GPU. We never pay for or proxy anyone's training.
3. **Private by design.** The app is self-hosted. Keys, datasets and weights stay on the user's machine or in their own cloud and Hugging Face (HF) accounts.
4. **Easy to install.** `git clone` + `docker compose up`, then open `http://localhost:3000`.
5. **Public showcase.** A demo build of the same front end on GitHub Pages, showing recorded real runs. It cannot train.
6. **Verifiable benchmarks.** A reproducible full vs LoRA vs QLoRA benchmark (memory, speed, quality) with a published method.

### Non-goals (v1)
- Multi-tenant SaaS, billing, or a shared hosted training service.
- Pretraining, RLHF/DPO/GRPO (DPO is a candidate for v2), or multi-node distributed training.
- Models larger than about 8B parameters.
- Training on AMD GPUs or Apple Silicon (MPS). These may work for LoRA but are not supported.

---

## 2. Users and core flow

**Primary user:** a developer, analyst or domain expert who has data and an idea, but no ML training setup.
**Secondary audience:** recruiters and engineers browsing the GitHub demo.

```
Connect compute ─► Upload dataset ─► New fine-tune ─► Live training ─► Evaluate & compare ─► Export
 (Settings)         (Datasets)        (Wizard)         (Run page)        (Playground)          (HF / zip / GGUF)
```

---

## 3. Architecture

```
┌──────────────── User's machine or their VM ────────────────┐          ┌──── User's compute ────┐
│                                                             │  JobSpec │ Modal  /  RunPod  /    │
│  Web UI (React SPA) ◄──► API (FastAPI) ◄──► SQLite          │ ───────► │ local GPU / agent      │
│                           │                                 │          │                        │
│                           ├── Backend adapters ─────────────┼──────────┤ runs byollm-trainer    │
│                           ├── Secrets vault (encrypted)     │ ◄─────── │ (same image everywhere)│
│                           └── Local data dir (/data)        │  events  │                        │
└─────────────────────────────────────────────────────────────┘          └───────────┬────────────┘
                                                                                     │ artifacts
                                                                   user's storage: Modal Volume /
                                                                   private HF repo / S3 bucket
```

### 3.1 Components

| Component | Tech | Responsibility |
|---|---|---|
| `web/` | Vite + React + TypeScript, Tailwind + shadcn/ui, TanStack Query, Recharts | All UI. Built as static files and served by the API. Has a `DEMO` build flag. |
| `server/` | Python 3.11, FastAPI, SQLModel + SQLite, uv | REST + Server-Sent Events (SSE) API, job orchestration, dataset handling, secrets, backend adapters. |
| `trainer/` (`byollm-trainer`) | transformers, peft, trl, bitsandbytes, datasets, accelerate | A standalone package. Input: a JobSpec. Output: an event stream + artifacts. Knows nothing about the web app. |
| `agent/` | Small Python CLI | Runs on a user's own GPU box. Polls the server for jobs (outbound connections only) and runs the trainer. |
| `docker/` | Dockerfiles + `docker-compose.yml` | `app` image (CPU only, small) and `trainer` image (CUDA). Optional `gpu` compose profile. |

**Why one process and SQLite:** the app is single-user and self-hosted, and all heavy work happens remotely. A job queue in Redis or Celery would add moving parts without adding value. A background asyncio supervisor in the API process tracks jobs and survives restarts by re-attaching to remote jobs recorded in SQLite.

### 3.2 Training targets ("backends")

Every backend implements one interface:

```python
class ComputeBackend(Protocol):
    def validate_credentials(self) -> CheckResult: ...
    def estimate(self, spec: JobSpec) -> Estimate: ...          # GPU type, $/hr, ETA
    def stage_inputs(self, spec: JobSpec, dataset: Path) -> StagedRef: ...
    def submit(self, spec: JobSpec, staged: StagedRef) -> RemoteHandle: ...
    def events(self, handle: RemoteHandle) -> AsyncIterator[Event]: ...
    def cancel(self, handle: RemoteHandle) -> None: ...
    def fetch_artifacts(self, handle: RemoteHandle, dest: Path) -> None: ...
```

| Backend | Credentials | Data in | Events back | Notes |
|---|---|---|---|---|
| **Modal** (default for v1) | Modal token ID + secret | Modal Volume in the user's workspace | `modal.Queue` (polled) | Simplest path: per-second billing, GPU picked per job (T4 / L4 / A10G / A100). |
| **RunPod** | RunPod API key | Private HF dataset repo or S3-compatible bucket | Serverless streaming output, or polling pod logs | Decide in M2 whether to use Serverless or on-demand Pods. |
| **Local GPU** | none | Bind-mounted `/data` | Subprocess stdout (JSONL) | Turned on by the `gpu` compose profile; needs an NVIDIA GPU + NVIDIA Container Toolkit. |
| **Agent** | One-time pairing token | Agent downloads from the server | Agent pushes events to the server | For a GPU box that can reach the server (LAN or Tailscale). |

> ⚠ To check in M0/M2: the exact Modal and RunPod APIs for (a) launching our image with the user's token, (b) streaming events, (c) cancelling. Pull-based event channels are required because the self-hosted server usually **cannot** receive callbacks from the cloud (it sits on localhost).

### 3.3 JobSpec (the contract between app and trainer)

```json
{
  "job_id": "ft_01JF...",
  "task": "text_sft",                       // text_sft | vlm_sft | image_cls
  "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
  "method": "qlora",                        // full | lora | qlora
  "dataset": { "uri": "volume://byollm/datasets/ds_123", "format": "chat_jsonl",
               "eval_split": 0.1, "max_seq_len": 1024 },
  "lora": { "r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "auto" },
  "train": { "epochs": 3, "lr": 2e-4, "batch_size": 4, "grad_accum": 4,
             "scheduler": "cosine", "warmup_ratio": 0.03, "precision": "bf16",
             "gradient_checkpointing": true, "seed": 42 },
  "eval": { "every_steps": 50, "metrics": ["loss", "perplexity"] },
  "output": { "uri": "volume://byollm/runs/ft_01JF...", "push_to_hub": null },
  "compute": { "backend": "modal", "gpu": "A10G", "timeout_min": 120 }
}
```

### 3.4 Event stream (trainer → app)

Events are newline-delimited JSON, carried over whatever channel the backend uses, and turned into SSE for the browser.

```json
{"type":"status","ts":...,"state":"loading_model"}
{"type":"metric","ts":...,"step":120,"epoch":0.4,"loss":1.23,"lr":1.9e-4,"tokens_per_s":4120,"gpu_mem_gb":7.8}
{"type":"eval","ts":...,"step":150,"eval_loss":1.31,"perplexity":3.7}
{"type":"log","ts":...,"level":"info","msg":"..."}
{"type":"artifact","ts":...,"kind":"adapter","uri":"volume://.../adapter"}
{"type":"status","ts":...,"state":"succeeded","summary":{"peak_mem_gb":8.1,"wall_s":712}}
```

Job states: `queued → staging → provisioning → loading_model → training → evaluating → saving → succeeded | failed | cancelled`.

---

## 4. Features (v1)

### 4.1 Settings → Compute and accounts
- Add, test and remove credentials for Modal, RunPod and Hugging Face. **Test connection** runs a cheap API call.
- Pair an agent: shows a one-time token + the command to run on the GPU box.
- Local GPU card: detected GPU name and VRAM, or "not available".

### 4.2 Datasets
- Upload CSV / JSONL / Parquet / ZIP, or import from an HF dataset ID.
- **Text formats:** `messages` (chat), `instruction/input/output` (Alpaca-style), `prompt/completion`, and raw text. A **column mapper** handles anything else.
- **VLM format:** ZIP of images + JSONL `{image, prompt, response}`.
- **Classification format:** ZIP with one folder per class, or CSV `{path, label}`.
- Validation report: row count, empty or duplicate rows, token-length histogram (for the chosen model's tokenizer), class balance, and a preview of 5 rows rendered in the model's chat template.
- Train/eval split control.
- *(v1.1)* **Data assistant:** paste documents, and an LLM (user's API key) drafts Q&A pairs for the user to review before saving.

### 4.3 New fine-tune wizard
1. **Task:** Chat/instruction (text), Vision-language, or Image classification.
2. **Base model:** picked from a curated catalog (`server/catalog/models.yaml`) with size, license, whether it's gated on HF, and supported methods. An "advanced" field takes any HF model ID, with a warning.
3. **Method + preset:** Quick / Balanced / Quality, mapped to rank, epochs, lr and sequence length. An "Advanced" drawer exposes every JobSpec field.
4. **Compute:** backend + GPU type. Shows the **memory estimate** ("~7.9 GB of 24 GB ✅") and a **time and cost estimate**. The app blocks configurations that won't fit, and suggests QLoRA, a shorter sequence length or a smaller batch.
5. **Review & launch:** a summary plus "View JobSpec JSON".

Initial catalog (exact IDs to be checked in M1):

| Task | Models |
|---|---|
| Text | SmolLM2 135M / 360M / 1.7B, Qwen2.5 0.5B / 1.5B / 3B Instruct, Llama 3.2 1B / 3B Instruct (gated) |
| VLM | SmolVLM 256M / 500M, Qwen2-VL 2B Instruct |
| Image classification | ViT-Base, ConvNeXt-Tiny, DINOv2-Small |

### 4.4 Run page
- Live state timeline, loss and eval-loss curves, lr, tokens/s, GPU memory, and streaming logs.
- Cancel, clone ("re-run with changes"), and download logs.
- On failure: a plain-English explanation of common errors (out of GPU memory, gated model not accepted, bad credentials) plus the raw traceback.

### 4.5 Evaluate and compare
- **Metrics:** eval loss / perplexity (text, VLM); accuracy, F1 and confusion matrix (classification); optional exact-match / ROUGE-L against held-out references.
- **Playground:** side-by-side **base vs fine-tuned** (or run A vs run B) on the same prompt or image. Inference runs as a short-lived job on the same backend. Tiny models can run on the local CPU.
- **Run comparison table:** pick several runs and compare their settings and metrics.

### 4.6 Export
- Download the LoRA adapter (safetensors) or the merged full model.
- Push to the user's HF Hub repo (private by default), with an auto-generated model card listing the base model, data stats, settings and metrics.
- *(v1.1)* GGUF export for Ollama / llama.cpp.

### 4.7 Benchmark page
- One fixed recipe, scripted end to end (`benchmarks/run.py`), is run with **full vs LoRA vs QLoRA** on the same model, data and GPU.
- Reported for each run: peak GPU memory, sec/step, tokens/s, total wall time, final eval loss and task score.
- The results JSON, the exact commit, the GPU type and the commands are all published, and the demo site displays them.
- **Integrity rule:** we publish what we measure. Typically QLoRA cuts memory sharply but can be *slower* per step than LoRA. If the measured numbers differ from the current resume line ("up to 50% less memory, 63% faster"), **the resume gets updated to match the benchmark**, not the other way round.

---

## 5. Deployment modes (how users run it)

The same repo and the same `docker compose up` work in all three modes. Only *where* the app runs and *how you reach it* change.

### Mode A: Laptop (default)
- `docker compose up`, then open `http://localhost:3000`. The app listens only on `127.0.0.1`.
- Training goes to Modal / RunPod (or the local GPU, if there is one). No login is needed because nothing is exposed to the network.

### Mode B: A small cloud VM (CPU only) as the control center
For users who want the app always on, reachable from anywhere, or shared with a small team. The VM can be cheap (2 vCPU / 4 GB, e.g. EC2 t3.medium, a Hetzner CX22 or a DigitalOcean droplet), because GPUs still come from Modal / RunPod.

```bash
ssh user@my-vm
git clone https://github.com/<owner>/build-your-llm && cd build-your-llm
cp .env.example .env            # set BYOLLM_ADMIN_PASSWORD, BYOLLM_SECRET_KEY
docker compose up -d
```

How to open the web app, from safest to most exposed:
1. **SSH tunnel (recommended, zero exposure):** `ssh -L 3000:localhost:3000 user@my-vm`, then open `http://localhost:3000` on your laptop. The app stays bound to `127.0.0.1` on the VM.
2. **Private network (Tailscale / WireGuard):** set `BYOLLM_HOST=0.0.0.0` and firewall the VM so only the tailnet can reach it. Teammates on the tailnet use `http://my-vm:3000`.
3. **Public URL:** `docker compose --profile public up -d` adds a **Caddy** reverse proxy with automatic HTTPS for `BYOLLM_DOMAIN`. The app **refuses to start** in this mode unless `BYOLLM_ADMIN_PASSWORD` is set. It has login, secure session cookies and rate-limited sign-in.

### Mode C: All-in-one GPU VM (most private)
The app **and** the training both run on one GPU VM (e.g. a RunPod Pod, AWS g5/g6, GCP with an L4). Data never leaves that machine.

```bash
docker compose --profile gpu up -d        # app + local GPU backend
```

You reach it the same ways as Mode B (tunnel / Tailscale / public with login). Tip: stop the VM when idle, since GPU VMs bill by the hour.

### Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `BYOLLM_HOST` | `127.0.0.1` | Bind address. Anything else requires auth. |
| `BYOLLM_PORT` | `3000` | Port. |
| `BYOLLM_DATA_DIR` | `./data` | SQLite, datasets, downloaded artifacts. |
| `BYOLLM_SECRET_KEY` | auto-generated into `data/secret.key` | Encrypts stored credentials. |
| `BYOLLM_ADMIN_PASSWORD` | unset | Turns on login. Required when exposed. |
| `BYOLLM_DOMAIN` | unset | Domain for the Caddy HTTPS profile. |

---

## 6. Security and privacy
- **Exposure:** listens on localhost by default. The app refuses to listen on a non-local address without auth.
- **Secrets:** stored encrypted (Fernet) in SQLite. The key lives in `data/secret.key` (file mode 600) or comes from `BYOLLM_SECRET_KEY`. Secrets are never returned by the API (only `••••1234`), never logged, and never included in exports or bug reports. Threat model: this protects a copied database file, not a fully compromised host.
- **Least privilege:** the docs explain how to create scoped tokens (an HF fine-grained token with write access to one namespace, a dedicated Modal workspace, etc.).
- **Model loading:** `trust_remote_code=False` by default. Users must explicitly confirm before running a model that needs it. Weights load from safetensors only.
- **Uploads:** size limits, safe ZIP extraction (no path traversal), and type checks.
- **No telemetry.** Nothing is sent anywhere except the user's own configured providers.
- **Demo build:** contains no backend, no credential forms that submit anywhere, and only pre-recorded fixtures.

---

## 7. Demo site (GitHub Pages)
- Same `web/` code, built with `VITE_DEMO=1`. API calls are served by **Mock Service Worker** handlers that replay fixtures from `web/demo/fixtures/`.
- Fixtures are **recorded from real runs** by `byollm record-demo <run_id>`, which exports metrics, logs, eval results and playground outputs with all secrets and URIs removed.
- Training "replays" its recorded loss curve over about 20 s so visitors can watch it work.
- A persistent banner reads: *"Demo mode: training is simulated from a real recorded run. Clone the repo to train on your own compute."*
- Deployed by a GitHub Actions workflow on every push to `main`.

---

## 8. Repo layout

```
build-your-llm/
├── web/                 # React SPA (+ demo/ fixtures, MSW handlers)
├── server/              # FastAPI app
│   ├── api/             # routes
│   ├── backends/        # modal.py, runpod.py, local.py, agent.py
│   ├── catalog/         # models.yaml, presets.yaml
│   ├── core/            # jobs, datasets, secrets, estimator
│   └── tests/
├── trainer/             # byollm-trainer package (text_sft, vlm_sft, image_cls)
│   └── tests/           # CPU tests with tiny models
├── agent/               # byollm-agent CLI
├── benchmarks/          # scripted benchmark + results/
├── docker/              # Dockerfile.app, Dockerfile.trainer, Caddyfile
├── docker-compose.yml   # profiles: default, gpu, public
├── .env.example
├── .github/workflows/   # ci.yml, pages.yml, trainer-image.yml
├── SPEC.md
└── README.md
```

---

## 9. Development without a GPU
- All UI, API and backend-adapter work happens on a CPU laptop.
- Trainer tests run on CPU with tiny models (e.g. `SmolLM2-135M`, `hf-internal-testing` tiny models) for a few steps, in CI too.
- QLoRA, VLM and benchmark runs go to the developer's own Modal account (the same path users take).
- The local-GPU backend and agent are tested on a rented Modal / RunPod GPU.

---

## 10. Milestones

| # | Milestone | Done when |
|---|---|---|
| **M0** | Trainer core + Modal (CLI only) | `byollm-trainer` runs LoRA on CPU (tiny model) and QLoRA on Modal (Qwen2.5-0.5B), streams events, and saves the adapter to a Modal Volume. CPU tests are green in CI. |
| **M1** | App skeleton | `docker compose up` serves the UI. Settings (Modal + HF creds), dataset upload + validation, wizard → launches a Modal job → live run page. |
| **M2** | Evaluate + export | Playground (base vs fine-tuned), metrics, adapter/merged download, push to HF. |
| **M3** | Vision tasks ✅ | VLM SFT and image classification work from start to finish: zip upload and validation, pre-flight estimate, training, accuracy/F1/confusion matrix, try-an-image playground, export. Verified on CPU; also verified on a Modal T4 (VLM QLoRA and image classification). |
| **M4** | Demo site + benchmarks ✅ | Benchmark published (bench/, README, in-app Benchmark page). Recorded fixtures (web/scripts/record_demo.py). GitHub Pages demo built by CI from the real UI in demo mode. Screenshots/GIFs in the README: not yet. |
| **M5** | Self-hosting hardening | Local GPU profile, agent, auth + Caddy public profile, cloud-VM deploy docs. |
| v1.1 | RunPod + extras | **RunPod backend** (built and tested against a simulated pod; hidden behind `BYOLLM_EXPERIMENTAL_RUNPOD=1` until verified on real RunPod), data assistant, GGUF export, DPO. |

Rough pace: M0–M1 in about 1 week, M2–M4 in about 2 weeks, and M5 in about 1 week.

---

## 11. Open questions
1. ~~RunPod: Serverless or Pods?~~ Decided: on-demand Pods (API v2) running a small in-pod server reached through RunPod's HTTPS proxy, always terminated, plus a `stopAt` deadline. Ships in v1.1.
2. ~~Data staging for RunPod~~ Decided: uploaded directly to the pod over the authenticated proxy; no third-party storage.
3. **Unsloth:** use it as an optional faster path for supported text models? It adds dependency risk. Evaluate it after M0.
4. **Multi-user (Mode B teams):** v1 has one admin login. Are per-user accounts needed?
5. ~~Benchmark recipe~~ Decided: Qwen2.5-1.5B-Instruct, b-mc2/sql-create-context (2,000 / 200 rows), Modal A10G; results in README and `bench/results/`.
6. **Name:** "Build Your LLM" / CLI `byollm`. Check that the name is available on GitHub/PyPI.
