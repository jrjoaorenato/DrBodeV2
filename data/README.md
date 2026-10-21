# Datasets

Overview of the DrBode dataset configurations and their relationships (paper, Table "Overview of the DrBode dataset configurations").

| Dataset / configuration | Samples | Relationship and purpose | Link |
|---|---:|---|---|
| Original DrBode corpus | 121,744 | Original corpus used as the starting point | |
| Newly added instruction–response examples | 228,192 | Additional translated and curated examples | |
| `drbode_v2_reasoning_off` | 349,936 | Original DrBode corpus plus newly added instruction–response examples without explicit reasoning traces | [recogna-nlp/drbode_v2_reasoning_off](https://huggingface.co/datasets/recogna-nlp/drbode_v2_reasoning_off) |
| `drbode_v2_reasoning` | 46,878 | Separate reasoning-oriented corpus containing explicit reasoning traces | [recogna-nlp/drbode_reasoning](https://huggingface.co/datasets/recogna-nlp/drbode_reasoning) |
| `drbode_v2_expanded` | 396,814 | Combined SFT corpus formed by merging `drbode_v2_reasoning_off` and `drbode_v2_reasoning` | |
| Preference-alignment corpus | 63,325 | Separate corpus used for preference-based alignment; excluded from the SFT total | [recogna-nlp/drbode_v2_dpo](https://huggingface.co/datasets/recogna-nlp/drbode_v2_dpo) |

## Benchmarks

| Benchmark | Link |
|---|---|
| DrBodeBench-V2 | [recogna-nlp/drbodebenchv2](https://huggingface.co/datasets/recogna-nlp/drbodebenchv2) |
| DrBodeBench-Disc | [recogna-nlp/drbodebench-disc](https://huggingface.co/datasets/recogna-nlp/drbodebench-disc) |
| HealthQA-BR (external) | [Larxel/healthqa-br](https://huggingface.co/datasets/Larxel/healthqa-br) |
