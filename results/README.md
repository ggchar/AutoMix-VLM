# Evaluation Results

Committed Tesla T4 evaluation artifacts for all 10 configurations reported in Section 4 of the paper (`fp16`, `uniform_int8`, `uniform_int4`, `vision_int4`, `text_int4`, and `automix_1.30` through `automix_3.00`):

- `<config>.json`: Summary metrics (static/peak VRAM in GiB, TextVQA VQA accuracy, POPE adversarial accuracy/F1/yes-ratio, TTFT, and decoding throughput).
- `<config>_textvqa.jsonl` / `<config>_pope.jsonl`: Per-sample predictions across the 400 evaluation questions (seed 0) used for auditing and paired bootstrap confidence intervals.

Regenerate the summary table and LaTeX Table 4 rows with paired bootstrap 95% confidence intervals (CPU only):

```bash
python -m src.evaluation.summarize
python -m src.evaluation.automix_table
```
