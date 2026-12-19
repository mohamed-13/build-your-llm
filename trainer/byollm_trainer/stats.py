"""Dataset statistics for the pre-flight plan (shared by the CLI and the web server).

Text: tokenize every row with the model's tokenizer. Image classification: count images.
Vision-language: encode a sample with the model's real processor (image tokens depend on the
model) and scale up. Raises DataError for bad data; model download errors propagate.
"""

from __future__ import annotations

from typing import Any

from .data import Report, prepare
from .spec import JobSpec

VLM_STATS_SAMPLE = 40  # rows encoded to estimate tokens (images make encoding slow-ish)


def dataset_stats(spec: JobSpec, hf_token: str | None = None) -> tuple[dict[str, Any] | None, Report]:
    d = spec.dataset
    if spec.task == "text_sft":
        from transformers import AutoTokenizer

        from .tokenization import encode_all, summarize_token_stats

        train, evals, report = prepare(d.uri, d.format, d.column_map, d.system_prompt, d.eval_split, spec.train.seed)
        tok = AutoTokenizer.from_pretrained(spec.base_model, token=hf_token, trust_remote_code=spec.trust_remote_code)
        encode_all(train + evals, tok, d.max_seq_len, report)
        summarize_token_stats(report)
        return report.token_stats, report

    from .vision_data import prepare_images

    train, evals, report = prepare_images(d.uri, spec.task, d.eval_split, spec.train.seed, d.system_prompt)
    if spec.task == "image_cls":
        report.token_stats = {"images": len(train) + len(evals)}
        return report.token_stats, report

    from transformers import AutoProcessor

    from .vision_train import configure_vlm_processor, encode_vlm

    proc = AutoProcessor.from_pretrained(spec.base_model, token=hf_token, trust_remote_code=spec.trust_remote_code)
    configure_vlm_processor(proc, d.image_size)
    rows = train + evals
    sample = rows[:VLM_STATS_SAMPLE]
    lens, too_long = [], 0
    for ex in sample:
        r = encode_vlm(proc, ex, d.max_seq_len)
        if isinstance(r, str):
            too_long += r.startswith("too long")
        else:
            lens.append(len(r["input_ids"]))
    lens.sort()
    if lens:
        scale = len(rows) / len(sample)
        report.token_stats = {
            "min": lens[0], "median": lens[len(lens) // 2], "p95": lens[int(0.95 * (len(lens) - 1))],
            "max": lens[-1], "total_tokens": int(sum(lens) * scale), "max_seq_len": d.max_seq_len,
            "truncated": 0, "sampled_rows": len(sample), "note": "includes image tokens"}
    if too_long:
        report.warnings.append(f"{too_long} of {len(sample)} sampled rows are longer than max_seq_len "
                               f"({d.max_seq_len}) and will be skipped. Raise max_seq_len or lower the image size.")
    return report.token_stats, report
