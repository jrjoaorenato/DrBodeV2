import os
import json
import pandas as pd
import numpy as np
from glob import glob

RESULTS_PATH = os.environ.get("RESULTS_PATH", "_results_discursivo/geval_ready")

def load_all_eval_files(results_path):
    all_rows = []

    eval_files = glob(os.path.join(results_path, "**/*_eval.json"), recursive=True)

    print(f"Found {len(eval_files)} eval files")
    for file in eval_files:
        model_name = os.path.basename(file).replace("_eval.json", "")

        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        for item in data:
            row = {
                "model_name": model_name,
                "question_key": item.get("question_key"),

                "bleu": item.get("bleu_score", np.nan),
                "bert_precision": item.get("bert_precision", np.nan),
                "bert_recall": item.get("bert_recall", np.nan),
                "bert_f1": item.get("bert_f1", np.nan),

                "geval_score": item.get("geval_score", np.nan),
                "geval_success": item.get("geval_success", None),
            }
            all_rows.append(row)

    df = pd.DataFrame(all_rows)
    return df


def compute_aggregate_metrics(df, only_valid_geval=False):
    df_clean = df.copy()

    # Optional: remove failed GEval cases
    if only_valid_geval:
        df_clean = df_clean[df_clean["geval_success"] == True]

    metrics = ["bleu", "bert_precision", "bert_recall", "bert_f1", "geval_score"]

    agg = df_clean.groupby("model_name")[metrics].agg(
        ["count", "mean", "std", "min", "max"]
    )

    # flatten columns
    agg.columns = ["_".join(col) for col in agg.columns]

    return agg.sort_values("geval_score_mean", ascending=False)


def compute_success_rate(df):
    success = df.groupby("model_name")["geval_success"].mean()
    return success.rename("geval_success_rate")


# ===== RUN =====
df = load_all_eval_files(RESULTS_PATH)

print("\nRaw shape:", df.shape)

agg = compute_aggregate_metrics(df, only_valid_geval=False)
success = compute_success_rate(df)

final_table = agg.merge(success, on="model_name")

print("\n📊 FINAL METRICS")
print(final_table.round(4))

# Optional: save
final_table.to_csv("geval_summary.csv")