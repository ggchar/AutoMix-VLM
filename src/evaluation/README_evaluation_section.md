## Evaluation (Section 4 of the report)

All Section 4 numbers were measured on one NVIDIA Tesla T4 (Google Colab), PyTorch 2.14.1, Transformers 4.51.0.
Results for every configuration, including every individual prediction, are in `results/`.

Evaluate one checkpoint (run from the repo root; needs a CUDA GPU):

```bash
# 400 TextVQA (validation) + 400 POPE (adversarial), plus memory and latency
python -m src.evaluation.run_eval --model_dir checkpoints/SmolVLM2-2.2B-Instruct --tag fp16

# quantized checkpoints: compress first, then evaluate
python src/quantization/model_compressor.py --config_path smolvlm2_uniform_int4.json --output_dir checkpoints/SmolVLM2-Uniform-INT4
python -m src.evaluation.run_eval --model_dir checkpoints/SmolVLM2-Uniform-INT4 --tag uniform_int4 --probe_runs 3

# accuracy only (skips the slow latency probe; static memory is still recorded)
python -m src.evaluation.run_eval --model_dir <checkpoint> --tag <name> --tasks textvqa pope
```

Component ablation (vision-only and language-only INT4):

```bash
python -m src.evaluation.make_component_configs   # writes quantization_configs/{vision,text}_int4.json
```

AutoMix-VLM configurations (Table 4). Each budget is compressed, evaluated on the same questions as the
baselines, zipped, and its checkpoint deleted; finished budgets are skipped on a rerun:

```bash
python -m src.evaluation.run_automix --list                 # which config file belongs to which budget
python -m src.evaluation.run_automix --budgets 1.30 1.50    # run your share (default: all five)
python -m src.evaluation.automix_table --calib_ids calib_ids.json   # Table 4 rows, paired CIs, calibration overlap
```

Summary table, report numbers, and figures:

```bash
python -m src.evaluation.summarize                       # markdown table of results/*.json
python scripts/report_figures/compute.py results nums.json
python scripts/report_figures/figures.py nums.json figures
python -m pytest tests/test_eval_metrics.py              # scoring unit tests (no GPU)
```

Notes: every configuration answers the same questions (seed 0). TextVQA is scored with VQA soft accuracy on the first line of each reply. Quantized checkpoints need the base model's generation config, which `src/evaluation/model_io.py` restores automatically.
