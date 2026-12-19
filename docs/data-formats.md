# Accepted training data

This page lists exactly what data Build Your LLM accepts, how each format is interpreted, and what the validator checks before any GPU time is spent.

| Task | Status |
|---|---|
| [1. Text fine-tuning (chat / instruction)](#1-text-fine-tuning-task-text_sft) | **Implemented (M0)** |
| [2. Vision-language fine-tuning](#2-vision-language-fine-tuning-task-vlm_sft) | Implemented (M3) |
| [3. Image classification](#3-image-classification-task-image_cls) | Implemented (M3) |

**Where your data goes:** the file stays on the machine running the app until you launch a job. It is then copied **only** to the compute you chose (your Modal Volume, your RunPod storage, or your own GPU box). It is never sent to us.

---

## 1. Text fine-tuning (task `text_sft`)

Teaches a language model to answer the way your examples do: a support bot's tone, a text-to-query translator, a classifier that replies with a label, and so on.

### 1.1 File types

| Type | Extension | Notes |
|---|---|---|
| JSON Lines | `.jsonl` | **Recommended.** One JSON object per line. |
| JSON | `.json` | A single top-level **array** of objects. |
| CSV | `.csv` | UTF-8, first row is the header, standard `"` quoting. Commas, quotes and newlines inside cells must be quoted. |
| Parquet | `.parquet` | Columns as described below. |
| Hugging Face dataset | `hf://<owner>/<name>` | Optional `:<split>` suffix, e.g. `hf://tatsu-lab/alpaca:train`. Public datasets need no token. |

All text must be **UTF-8**. Maximum upload size in the app: **2 GB** per file.

### 1.2 Row formats (auto-detected)

Each row must match **one** of the four formats below. The format is detected from the column names, checked in this order. All rows in a file must use the same format. If your columns have other names, use the **column mapper** in the app, or `column_map` in the job spec, to rename them.

#### A. Chat (`messages`) (best for multi-turn assistants)

```json
{"messages": [
  {"role": "system",    "content": "You translate questions into MongoDB queries."},
  {"role": "user",      "content": "Orders over $500 from last week"},
  {"role": "assistant", "content": "db.orders.find({ total: { $gt: 500 }, createdAt: { $gte: ISODate(\"2026-12-11\") } })"}
]}
```

Rules:
- `role` must be one of `system`, `user`, `assistant`. `content` must be a non-empty string.
- At most one `system` message, and it must come first.
- At least one `user` message and one `assistant` message. The **last message must be from the `assistant`**.
- Multi-turn conversations are fine (`user → assistant → user → assistant …`).
- **The model learns only from `assistant` messages.** System and user text is context only (it is excluded from the training loss).
- In CSV, the `messages` cell must contain the JSON array as a string. JSONL is much easier for this format.

#### B. Instruction (Alpaca-style)

| Column | Required | Meaning |
|---|---|---|
| `instruction` | yes | The task or question. |
| `input` | no | Extra context for the task (may be empty). |
| `output` | yes | The ideal answer. Aliases accepted: `response`, `answer`. |
| `system` | no | A per-row system prompt. |

```csv
instruction,input,output
"Classify the sentiment.","The delivery was late and the box was crushed.","negative"
"Summarize in one sentence.","<long text>","<one-sentence summary>"
```

Converted to chat as: user = `instruction` (+ a blank line + `input` if present), assistant = `output`. Only `output` is learned.

#### C. Prompt / completion

| Column | Required | Meaning |
|---|---|---|
| `prompt` | yes | What the model is given. |
| `completion` | yes | What the model should produce. |
| `system` | no | A per-row system prompt. |

```json
{"prompt": "Total revenue by region in 2025", "completion": "db.sales.aggregate([...])"}
```

Converted to chat as user = `prompt`, assistant = `completion`. Only `completion` is learned.

#### D. Raw text (continued pre-training / domain adaptation)

| Column | Required | Meaning |
|---|---|---|
| `text` | yes | Any text: documentation, articles, notes. |

The model learns from **every token**. Use this to soak up a domain's vocabulary and style, not to teach question → answer behaviour. Chat templates are not applied.

### 1.3 Optional columns (any format)

| Column | Meaning |
|---|---|
| `split` | `train` or `eval`. Rows marked `eval` are held out for evaluation, and the `eval_split` fraction is then ignored. |
| `id` | Your own identifier. Kept for reference in reports, never trained on. |

Any other column is **ignored**, and the validator lists it so you notice typos.

### 1.4 How a row becomes training tokens

1. The row is converted to a chat (formats A–C) or kept as text (format D).
2. A **global system prompt** from the job (if set) is added to rows that have no system message.
3. The chat is rendered with the **base model's own chat template**. If the model has no template (a base, non-instruct model), a simple fallback is used:
   ```
   ### System:
   ...
   ### User:
   ...
   ### Assistant:
   ...<eos>
   ```
4. Tokens outside assistant replies are masked out of the loss (formats A–C).
5. Sequences longer than `max_seq_len` (default **1024** tokens) are **truncated from the end**, and the validator reports how many rows were affected. A row whose answer is cut off entirely is dropped.

### 1.5 Validation report (runs before training, free)

| Check | Result |
|---|---|
| File can't be read at all (not UTF-8, `.json` not an array, broken CSV, unsupported type) | **Error**: nothing runs |
| A single `.jsonl` line isn't valid JSON | That row is **dropped** (the rest is used) |
| No recognisable format, or more than half the rows invalid (mixed formats) | **Error** |
| Required field missing, empty, or wrong type in a row | Row **dropped**, reason + row number listed |
| Chat rules broken (bad role, last turn not assistant, …) | Row **dropped** |
| Exact duplicate rows | **Warning** + count (kept) |
| Fewer than **10** usable rows | **Error** |
| Fewer than **100** usable rows | **Warning**: results are usually weak below a few hundred examples |
| Rows longer than `max_seq_len` | **Warning** + count (truncated) |
| Unknown columns | **Info**: listed |
| `eval` split smaller than 5 rows | **Warning** |

The report also includes: detected format, row counts (total / usable / train / eval), and token-length stats (min / median / p95 / max) when a model is selected.

### 1.6 How much data?

| Goal | Rough size |
|---|---|
| Output format / style (JSON shape, tone, labels) | 100 – 1,000 rows |
| A narrow skill (text-to-query, extraction, classification) | 500 – 5,000 rows |
| Domain knowledge (raw text) | 1M+ tokens; for factual recall, consider retrieval (RAG) instead |

Quality beats quantity: 300 clean, consistent examples usually beat 3,000 noisy ones.

---

## 2. Vision-language fine-tuning (task `vlm_sft`)

Teaches a vision-language model to answer questions about images: describing product photos, reading forms, spotting defects.

**Upload:** one `.zip` containing a `data.jsonl` (or `data.csv`) plus the images, with image paths given relative to the zip root:

```
my-dataset.zip
├── data.jsonl
└── images/
    ├── 0001.jpg
    └── 0002.png
```

**Row format: simple** (one image, one question, one answer):

```json
{"image": "images/0001.jpg", "prompt": "What defect is visible?", "response": "A hairline crack near the left hinge."}
```

**Row format: chat** (multi-turn about one image):

```json
{"image": "images/0002.png", "messages": [
  {"role": "user", "content": "What is the invoice total?"},
  {"role": "assistant", "content": "$1,240.00"},
  {"role": "user", "content": "And the due date?"},
  {"role": "assistant", "content": "January 15, 2027"}
]}
```

Rules:
- Images: `.jpg`, `.jpeg`, `.png`, `.webp`. Max **10 MB** each. They are resized to the model's input size automatically.
- **One image per row** in v1. The image is attached to the first user turn.
- Only assistant replies are learned (same as text chat). `question` / `answer` work as aliases for `prompt` / `response`.
- Each image becomes one fixed-size tile (**Image size**, default 512 px on the longest edge), so memory is predictable and the playground sees images exactly as training did. A row longer than **Max tokens** (text + image tokens) is skipped, not truncated, because cutting image tokens would break the example.
- LoRA trains the language model only; the vision encoder stays frozen (cheaper, and keeps the pretrained image features).
- Validation adds: missing or unreadable image files, unused images in the zip, and image size stats.
- Rough size: 200 – 5,000 rows.
- Example: `trainer/examples/shapes_vlm.zip` (36 synthetic shapes).

---

## 3. Image classification (task `image_cls`)

Trains an image model (ViT, ConvNeXt, DINOv2) to predict **one label per image**.

**Option A: one folder per class** (simplest):

```
my-dataset.zip
├── healthy/
│   ├── a.jpg
│   └── b.jpg
└── diseased/
    ├── c.jpg
    └── d.jpg
```

The folder name is the label.

**Option B: a labels file**, a `.zip` with images plus `labels.csv`:

```csv
path,label,split
images/a.jpg,healthy,train
images/c.jpg,diseased,eval
```

`split` is optional, as in the text format.

Rules:
- Images: `.jpg`, `.jpeg`, `.png`, `.webp`, max **10 MB** each.
- At least **2 classes** and at least **5 images per class** (warning below 20).
- Single-label only in v1 (no multi-label).
- Validation adds: class balance chart, corrupt images, exact duplicate images, and duplicates found across train/eval (data leakage).
- The eval split is **stratified**: every class appears in it. After training you get accuracy, macro F1, per-class precision/recall and a confusion matrix.
- A new classification head is trained for your labels (fully); the backbone gets LoRA adapters, or is fully trained with **Full**. QLoRA is not offered: these models are already small.
- Rough size: 50 – 500+ images per class. Starting from a pretrained backbone (DINOv2) works well even with small sets.
- Example: `trainer/examples/shapes_cls.zip` (3 classes × 24 images).

---

## 4. Not accepted (v1)

- Preference pairs (`chosen` / `rejected`) for DPO: planned for v2.
- Audio, video, or multiple images per row.
- Tool-call / function-call transcripts (`tool` role).
- PDFs or Word files directly. Convert them to text first (the planned **data assistant** will help turn documents into Q&A rows).
- Encrypted or password-protected archives.
