"""Full fine-tuning vs LoRA vs QLoRA: same model, data, steps and GPU. Runs on YOUR Modal account.

What it measures (all from the app's real training path, `byollm_trainer.train.run`):
  peak GPU memory, training time and throughput, eval loss, exact-match SQL accuracy on
  held-out questions, and the pre-flight estimator's memory prediction vs the measurement.

Usage (from the repo root, after `modal token new`):
  uv run --project trainer python bench/run_benchmark.py --gpu A10G
  uv run --project trainer python bench/run_benchmark.py --gpu A10G --methods lora qlora --steps 50

Data: b-mc2/sql-create-context (CC BY 4.0), a fixed sample of 2,000 train + 200 eval rows.
Results: bench/results/<gpu>-<model>.json and .md (the .md table is what the README shows).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data" / "sql_create_context_2200.jsonl"
RESULTS = HERE / "results"
SYSTEM = "You write a single SQLite query that answers the question, using only the given schema. Reply with SQL only."


def prepare_data(n_train: int = 2000, n_eval: int = 200, seed: int = 0) -> Path:
    if DATA.exists():
        return DATA
    from datasets import load_dataset

    ds = load_dataset("b-mc2/sql-create-context", split="train")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("w", encoding="utf-8") as f:
        for k, i in enumerate(idx[: n_train + n_eval]):
            r = ds[i]
            f.write(json.dumps({
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Schema:\n{r['context']}\n\nQuestion: {r['question']}"},
                    {"role": "assistant", "content": r["answer"]},
                ],
                "split": "eval" if k >= n_train else "train",
            }) + "\n")
    return DATA


def job_spec(method: str, args) -> dict:
    return {
        "job_id": f"bench_{args.gpu.lower()}_{method}_{int(time.time())}",
        "task": "text_sft",
        "base_model": args.model,
        "method": method,
        "dataset": {"uri": str(DATA), "max_seq_len": args.seq},
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
        "train": {"max_steps": args.steps, "batch_size": args.batch, "grad_accum": 1,
                  "lr": 3e-5 if method == "full" else 2e-4, "scheduler": "cosine", "warmup_ratio": 0.05,
                  "gradient_checkpointing": True, "logging_steps": 10, "seed": 0},
        "eval": {"every_steps": max(args.steps, 1), "generate_samples": args.gen, "max_new_tokens": 96},
        "output": {"uri": str(HERE / "runs" / method), "save_model": False},
        "compute": {"backend": "modal", "gpu": args.gpu, "timeout_min": 60},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", default="A10G")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--methods", nargs="+", default=["full", "lora", "qlora"])
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--gen", type=int, default=200, help="held-out rows answered for exact match")
    p.add_argument("--max-usd", type=float, default=5.0, help="stop before a run whose upper estimate would exceed this")
    p.add_argument("--best", action="store_true", help=(
        "second comparison: same total rows, each method at the largest batch (no gradient checkpointing) "
        "that the estimator says fits the GPU"))
    args = p.parse_args(argv)
    if args.best:
        return run_best(args)

    from byollm_trainer.estimate import GPUS, plan_job
    from byollm_trainer.events import ListSink
    from byollm_trainer.runners.modal_runner import run_on_modal
    from byollm_trainer.spec import JobSpec
    from byollm_trainer.stats import dataset_stats

    prepare_data()
    RESULTS.mkdir(exist_ok=True)
    out_json = RESULTS / f"{args.gpu.lower()}-{args.model.split('/')[-1].lower()}.json"
    results = json.loads(out_json.read_text()) if out_json.exists() else {}
    spent = sum(r.get("cost_usd", 0) for r in results.get("runs", {}).values())
    rate = GPUS[args.gpu]["usd_per_hr"]

    for method in args.methods:
        spec = JobSpec.model_validate(job_spec(method, args))
        stats, _ = dataset_stats(spec)
        plan = plan_job(spec, stats)
        hi = next(o["usd"][1] for o in plan.options if o["gpu"] == args.gpu)
        if spent + hi > args.max_usd:
            print(f"[skip] {method}: would risk ${spent + hi:.2f} > budget ${args.max_usd}", file=sys.stderr)
            continue
        print(f"[run] {method} on {args.gpu}: plan {plan.verdict}, ~{plan.memory['total_gb']} GB, "
              f"up to ${hi}", file=sys.stderr)
        sink = ListSink()
        t0 = time.time()
        try:
            summary = run_on_modal(spec, sink)
            error = None
        except Exception as e:  # noqa: BLE001 - record and continue with the next method
            summary, error = {}, f"{type(e).__name__}: {e}"
        wall = time.time() - t0
        cost = round(wall / 3600 * rate, 3)  # upper bound: includes container start + image pull
        spent += cost
        tokens = summary.get("tokens_seen") or 0
        runtime = summary.get("train_runtime_s") or 0
        results.setdefault("runs", {})[method] = {
            "error": error,
            "peak_mem_gb": summary.get("peak_mem_gb"),
            "predicted_mem_gb": plan.memory["total_gb"],
            "train_runtime_s": runtime,
            "tokens_per_s": round(tokens / runtime, 1) if runtime else None,
            "eval_loss": summary.get("eval_loss"),
            "exact_match": summary.get("exact_match"),
            "trainable_params": summary.get("trainable_params"),
            "total_params": summary.get("total_params"),
            "precision": summary.get("precision"),
            "device": summary.get("device"),
            "wall_s": round(wall, 1),
            "cost_usd": cost,
        }
        results["config"] = {"model": args.model, "gpu": args.gpu, "steps": args.steps, "batch": args.batch,
                             "seq_len": args.seq, "gen_eval_rows": args.gen, "data": "b-mc2/sql-create-context",
                             "data_rows": {"train": 2000, "eval": 200}, "date": time.strftime("%Y-%m-%d")}
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[done] {method}: {json.dumps(results['runs'][method])}", file=sys.stderr)

    (out_json.with_suffix(".md")).write_text(to_markdown(results), encoding="utf-8")
    print(to_markdown(results))
    print(f"total spent (upper bound): ${spent:.2f}", file=sys.stderr)
    return 0


def _record(summary: dict, error, plan, wall: float, rate: float, **extra) -> dict:
    tokens = summary.get("tokens_seen") or 0
    runtime = summary.get("train_runtime_s") or 0
    return {"error": error, "peak_mem_gb": summary.get("peak_mem_gb"), "predicted_mem_gb": plan.memory["total_gb"],
            "train_runtime_s": runtime, "tokens_per_s": round(tokens / runtime, 1) if runtime else None,
            "eval_loss": summary.get("eval_loss"), "exact_match": summary.get("exact_match"),
            "trainable_params": summary.get("trainable_params"), "total_params": summary.get("total_params"),
            "precision": summary.get("precision"), "device": summary.get("device"), "wall_s": round(wall, 1),
            "cost_usd": round(wall / 3600 * rate, 3), **extra}


def run_best(args) -> int:
    from byollm_trainer.estimate import GPUS, plan_job
    from byollm_trainer.events import ListSink
    from byollm_trainer.runners.modal_runner import run_on_modal
    from byollm_trainer.spec import JobSpec
    from byollm_trainer.stats import dataset_stats

    prepare_data()
    out_json = RESULTS / f"{args.gpu.lower()}-{args.model.split('/')[-1].lower()}.json"
    results = json.loads(out_json.read_text())
    spent = sum(r.get("cost_usd", 0) for r in results.get("runs", {}).values())
    best = results.setdefault("best", {"runs": {}})
    spent += sum(r.get("cost_usd", 0) for r in best["runs"].values())
    rows = args.steps * args.batch  # same number of training rows as the main comparison
    rate = GPUS[args.gpu]["usd_per_hr"]
    for method in args.methods:
        candidates = []
        for batch in (32, 16, 8):
            for ckpt in (False, True):
                d = job_spec(method, args)
                d["train"].update(batch_size=batch, max_steps=rows // batch, gradient_checkpointing=ckpt)
                spec = JobSpec.model_validate(d)
                stats, _ = dataset_stats(spec)
                plan = plan_job(spec, stats)
                if plan.verdict == "fits":
                    candidates.append((spec, plan, batch, ckpt))
        # Fastest first: no recomputation (checkpointing off), then the biggest batch.
        candidates.sort(key=lambda c: (c[3], -c[2]))
        for spec, plan, batch, ckpt in candidates:
            hi = next(o["usd"][1] for o in plan.options if o["gpu"] == args.gpu)
            if spent + hi > args.max_usd:
                print(f"[skip] {method}: budget", file=sys.stderr)
                break
            print(f"[run] best {method}: batch {batch}, checkpointing {ckpt}, ~{plan.memory['total_gb']} GB",
                  file=sys.stderr)
            t0 = time.time()
            try:
                summary, error = run_on_modal(spec, ListSink()), None
            except Exception as e:  # noqa: BLE001
                summary, error = {}, f"{type(e).__name__}: {e}"
            rec = _record(summary, error, plan, time.time() - t0, rate, batch=batch, gradient_checkpointing=ckpt,
                          steps=rows // batch)
            spent += rec["cost_usd"]
            if error:
                best.setdefault("attempts", []).append({"method": method, **rec})
                print(f"[fail] {method} batch {batch}: {error[:200]}", file=sys.stderr)
                continue  # e.g. out of memory: try the next, leaner setting
            best["runs"][method] = rec
            print(f"[done] best {method}: {json.dumps(rec)}", file=sys.stderr)
            break
    best["note"] = (f"Same {rows:,} training rows for every method. Each runs at the largest batch size, without "
                    "gradient checkpointing when possible, that the pre-flight estimator says fits the GPU, so the "
                    "memory a method saves is spent on speed.")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"total spent incl. main comparison (upper bound): ${spent:.2f}", file=sys.stderr)
    return 0


def to_markdown(results: dict) -> str:
    cfg, runs = results.get("config", {}), results.get("runs", {})
    full = runs.get("full") or {}

    def rel(v, base):
        """Change vs full fine-tuning, e.g. ' (-62%)'."""
        if v is None or not base:
            return ""
        return f" ({(v - base) / base * 100:+.0f}%)"

    lines = [
        f"**{cfg.get('model')} on a Modal {cfg.get('gpu')}**: {cfg.get('steps')} steps, batch {cfg.get('batch')}, "
        f"{cfg.get('seq_len')}-token rows, gradient checkpointing on for all, text-to-SQL "
        f"([b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context), 2,000 train / 200 held out). "
        f"Measured {cfg.get('date')}.",
        "",
        "| Method | Peak GPU memory | Training time | Throughput | Eval loss | Exact-match SQL | Trainable params | Estimator said |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in ("full", "lora", "qlora"):
        r = runs.get(m)
        if not r:
            continue
        if r.get("error"):
            lines.append(f"| {m.upper()} | failed: {r['error'][:80]} | | | | | | |")
            continue
        em = f"{100 * r['exact_match']:.1f}%" if r.get("exact_match") is not None else "–"
        pct = f"{100 * r['trainable_params'] / r['total_params']:.2f}%" if r.get("total_params") else "–"
        lines.append(
            f"| {'Full' if m == 'full' else m.upper()} | {r['peak_mem_gb']} GB{rel(r['peak_mem_gb'], full.get('peak_mem_gb')) if m != 'full' else ''} "
            f"| {r['train_runtime_s']:.0f} s{rel(r['train_runtime_s'], full.get('train_runtime_s')) if m != 'full' else ''} "
            f"| {r['tokens_per_s']:,.0f} tok/s | {r['eval_loss']:.4f} | {em} | {pct} | ~{r['predicted_mem_gb']} GB |")
    lines += ["", "Percentages compare with full fine-tuning. Memory is PyTorch's peak allocated memory during training; "
              "time is the training loop only (no model download or container start). Full fine-tuning keeps 16-bit "
              "(bf16) weights and optimizer state, as the app does by default, which is what lets it fit on a 24 GB GPU."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
