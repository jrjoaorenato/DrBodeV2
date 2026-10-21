# DrBodeV2

Code and resources for DrBode-V2 and the DrBodeBench benchmarks for Brazilian Portuguese medical question answering.

## Models

| Model | Link |
|---|---|
| DrBode-V2 | [recogna-nlp/doutor-bode-v2](https://huggingface.co/recogna-nlp/doutor-bode-v2) |
| Other fine-tuned models | Shared after institutional approval for release; see [`models/`](models/README.md) |

## Training datasets

| Dataset | Link |
|---|---|
| `drbode_v2_reasoning_off` | [recogna-nlp/drbode_v2_reasoning_off](https://huggingface.co/datasets/recogna-nlp/drbode_v2_reasoning_off) |
| `drbode_v2_reasoning` | [recogna-nlp/drbode_reasoning](https://huggingface.co/datasets/recogna-nlp/drbode_reasoning) |
| Preference dataset | [recogna-nlp/drbode_v2_dpo](https://huggingface.co/datasets/recogna-nlp/drbode_v2_dpo) |

Sizes and relationships: [`data/README.md`](data/README.md).

## Evaluation datasets

| Benchmark | Link |
|---|---|
| DrBodeBench-V2 | [recogna-nlp/drbodebenchv2](https://huggingface.co/datasets/recogna-nlp/drbodebenchv2) |
| DrBodeBench-Disc | [recogna-nlp/drbodebench-disc](https://huggingface.co/datasets/recogna-nlp/drbodebench-disc) |
| HealthQA-BR (external) | [Larxel/healthqa-br](https://huggingface.co/datasets/Larxel/healthqa-br) |

## Evaluation

All metrics reported in the paper (accuracy, Fleiss' κ, ECE, BLEU, BERTScore, G-Eval) and the statistical tests (McNemar, bootstrap CIs, Holm) can be reproduced with the code in this repository. See [`evaluation/README.md`](evaluation/README.md).

```bash
uv sync
uv run drbode-eval run-benchmark --config configs/paper/benchmark.yaml --model drbode-v2
```

## Repository layout

```
DrBodeV2/
├── configs/paper/        # evaluation configs following the paper protocol
├── data/                 # dataset sizes and relationships
├── dataset_validation/   # TBD
├── drbode_v2/            # DrBode-V2 training notebook
├── evaluation/           # benchmark scripts, discursive G-Eval, statistics
├── models/               # local folder for checkpoints
├── models.yaml           # model inventory (Hugging Face + local)
├── src/                  # evaluation package (drbode_eval, drbode_core)
└── tests/                # unit tests for the evaluation package
```

## Citation

TBD.

## License

TBD.
