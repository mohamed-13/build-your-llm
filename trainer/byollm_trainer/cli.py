"""Command line entry point.

    byollm-trainer validate --data FILE [--format auto] [--model MODEL] [--max-seq-len N]
    byollm-trainer train --spec job.json [--events-file events.jsonl]
    byollm-trainer modal --spec job.json [--gpu T4]
    byollm-trainer runpod --spec job.json [--gpu 'NVIDIA L4']

`train` writes events as JSON Lines to stdout (and optionally a file); exit code 0 = succeeded.
"""

from __future__ import annotations

import argparse
import json
import sys

from .data import DataError, prepare
from .events import FanoutSink, JsonlSink


def _validate(a: argparse.Namespace) -> int:
    try:
        train, evals, report = prepare(a.data, a.format, eval_split=a.eval_split)
        if a.model:
            from transformers import AutoTokenizer

            from .tokenization import encode_all, summarize_token_stats

            tok = AutoTokenizer.from_pretrained(a.model)
            encode_all(train + evals, tok, a.max_seq_len, report)
            summarize_token_stats(report)
    except DataError as e:
        report = e.report
        if report is None:
            print(json.dumps({"ok": False, "errors": [str(e)]}, indent=2))
            return 1
    print(json.dumps(report.to_dict(), indent=2, default=str))
    return 0 if report.ok else 1


def _train(a: argparse.Namespace) -> int:
    from .spec import JobSpec
    from .train import run

    spec = JobSpec.load(a.spec)
    # stdout carries only JSON events: route any stray print() from libraries to stderr.
    events_out, sys.stdout = sys.stdout, sys.stderr
    sinks = [JsonlSink(events_out)]
    events_file = open(a.events_file, "a", encoding="utf-8") if a.events_file else None
    if events_file:
        sinks.append(JsonlSink(events_file))
    try:
        run(spec, FanoutSink(*sinks))
        return 0
    except Exception:  # already reported as a 'failed' event
        return 1
    finally:
        sys.stdout = events_out
        if events_file:
            events_file.close()


def _plan(a: argparse.Namespace) -> int:
    from .estimate import plan_job, plan_to_dict
    from .spec import JobSpec
    from .tokenization import encode_all, summarize_token_stats

    spec = JobSpec.load(a.spec)
    if a.gpu:
        spec.compute.gpu = a.gpu
    stats = None
    if not spec.dataset.uri.startswith("hf://"):
        from transformers import AutoTokenizer

        train, evals, report = prepare(spec.dataset.uri, spec.dataset.format, spec.dataset.column_map,
                                       spec.dataset.system_prompt, spec.dataset.eval_split)
        encode_all(train + evals, AutoTokenizer.from_pretrained(spec.base_model), spec.dataset.max_seq_len, report)
        summarize_token_stats(report)
        stats = report.token_stats
    print(json.dumps(plan_to_dict(plan_job(spec, stats)), indent=2))
    return 0


def _modal(a: argparse.Namespace) -> int:
    from .runners.modal_runner import run_on_modal
    from .spec import JobSpec

    spec = JobSpec.load(a.spec)
    if a.gpu:
        spec.compute.gpu = a.gpu
    events_out, sys.stdout = sys.stdout, sys.stderr
    try:
        run_on_modal(spec, JsonlSink(events_out))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    finally:
        sys.stdout = events_out


def _runpod(a: argparse.Namespace) -> int:
    from .runners.runpod_runner import run_on_runpod
    from .spec import JobSpec

    spec = JobSpec.load(a.spec)
    if a.gpu:
        spec.compute.gpu = a.gpu
    events_out, sys.stdout = sys.stdout, sys.stderr
    try:
        run_on_runpod(spec, JsonlSink(events_out))  # key from RUNPOD_API_KEY
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    finally:
        sys.stdout = events_out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="byollm-trainer")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="Check a dataset and print a report (no GPU needed).")
    v.add_argument("--data", required=True, help="Path or hf://owner/name[:split]")
    v.add_argument("--format", default="auto", choices=["auto", "chat", "instruction", "prompt_completion", "text"])
    v.add_argument("--model", help="Also tokenize with this model to get token-length stats.")
    v.add_argument("--max-seq-len", type=int, default=1024)
    v.add_argument("--eval-split", type=float, default=0.1)
    v.set_defaults(fn=_validate)

    t = sub.add_parser("train", help="Run a fine-tuning job from a JobSpec JSON file.")
    t.add_argument("--spec", required=True)
    t.add_argument("--events-file", help="Also append events to this JSONL file.")
    t.set_defaults(fn=_train)

    pl = sub.add_parser("plan", help="Pre-flight: memory / fit / time / cost per GPU, with suggestions.")
    pl.add_argument("--spec", required=True)
    pl.add_argument("--gpu", help="Override compute.gpu")
    pl.set_defaults(fn=_plan)

    m = sub.add_parser("modal", help="Run a JobSpec on your own Modal account (needs `modal token new`).")
    m.add_argument("--spec", required=True)
    m.add_argument("--gpu", help="Override compute.gpu, e.g. T4, L4, A10G, A100")
    m.set_defaults(fn=_modal)

    r = sub.add_parser("runpod", help="Run a JobSpec on a pod in your RunPod account (needs RUNPOD_API_KEY).")
    r.add_argument("--spec", required=True)
    r.add_argument("--gpu", help="RunPod GPU type id, e.g. 'NVIDIA L4'")
    r.set_defaults(fn=_runpod)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
