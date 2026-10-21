# Statistical analysis

The statistical tests reported in the paper are implemented in the evaluation package:

| File | Content |
|---|---|
| [`src/drbode_eval/significance.py`](../../src/drbode_eval/significance.py) | Majority-vote and mean correctness across runs, paired bootstrap CIs (5,000 resamples), paired randomization test, exact McNemar test, matched odds ratio, Holm–Bonferroni correction |
| [`src/drbode_eval/metrics/multirun.py`](../../src/drbode_eval/metrics/multirun.py) | Fleiss' κ and Cohen's κ across runs, pairwise McNemar between runs |
| [`src/drbode_eval/metrics/classification.py`](../../src/drbode_eval/metrics/classification.py) | Accuracy and Expected Calibration Error (ECE) |

`drbode-eval run-benchmark` writes a `significance_vs_base.json` report (fine-tuned model vs. its base model, Holm-adjusted) next to the evaluation results.
