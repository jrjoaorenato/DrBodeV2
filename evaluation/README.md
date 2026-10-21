# Evaluation

All metrics in the paper can be reproduced with the code in this repository. Models are resolved through [`../models.yaml`](../models.yaml): public models from Hugging Face, local checkpoints from [`../models/`](../models/README.md).

| Benchmark | Code | Metrics |
|---|---|---|
| DrBodeBench-V2 | `drbode-eval` + [`configs/paper/drbodebench_v2.yaml`](../configs/paper/drbodebench_v2.yaml) | Accuracy, Fleiss' κ, ECE (3 runs) |
| HealthQA-BR | `drbode-eval` + [`configs/paper/healthqa_br.yaml`](../configs/paper/healthqa_br.yaml) | Accuracy, Fleiss' κ, ECE (3 runs) |
| DrBodeBench-Disc | [`drbodebench_disc/`](drbodebench_disc/) | BLEU, BERTScore F1, G-Eval (GPT-4o judge) |
| Statistical tests | [`statistics/`](statistics/README.md) | McNemar, bootstrap CIs, Holm, randomization test |

## Objective benchmarks (DrBodeBench-V2, HealthQA-BR)

Paper protocol: 3 runs with seeds 42/43/44, T=0.1, top-p=0.9.

```bash
uv sync
uv run drbode-eval run-benchmark --config configs/paper/benchmark.yaml --model drbode-v2
```

Replace `drbode-v2` with any key from `models.yaml`. For models with a `base-model` entry, a paired significance report against the base model (McNemar, bootstrap CI, Holm) is written to `results/paper/<model>/significance_vs_base.json`. Standalone scripts are also available in `drbodebench_v2/eval_drbodebench_v2.py` and `healthqa_br/eval_healthqa_br.py`.

## Open-ended benchmark (DrBodeBench-Disc)

```bash
export HF_TOKEN=...
export OPENAI_API_KEY=...

# 1. Generate answers (writes _results_discursivo/no_quant/)
python evaluation/drbodebench_disc/generate_discursive.py --no_quant \
    --dataset data/drbodebench-discursivo.json --models doutor_bode_v2 qwen3_8b_base

# 2. BLEU, BERTScore and G-Eval (judge: GPT-4o)
python evaluation/drbodebench_disc/run_geval.py

# 3. Aggregate per model
RESULTS_PATH=_results_discursivo/no_quant python evaluation/drbodebench_disc/aggregate_geval.py
```

`check_geval_errors.py` lists result files whose G-Eval calls failed (e.g. API quota errors) so they can be re-run.
