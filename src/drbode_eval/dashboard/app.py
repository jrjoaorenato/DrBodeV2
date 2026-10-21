from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from drbode_eval.dashboard.data import (
    LEADERBOARD_SPEC,
    DatasetResults,
    EvaluationRun,
    ModelGroup,
    discover_runs,
    group_by_model,
    leaderboard_dataframe,
    load_judge_details,
    load_predictions,
    load_significance_report,
    prediction_dataframe,
)
from drbode_eval.model_inventory import (
    model_base_id,
    model_display_name,
    read_model_inventory,
)


def main() -> None:
    st.set_page_config(page_title="Evaluation Leaderboard", layout="wide")
    st.title("Evaluation Leaderboard")
    st.caption("Read-only, model-centric exploration of drbode-eval artifacts.")

    root = Path("results/benchmark").expanduser()
    if not root.is_dir():
        st.error(f"Results root does not exist or is not a directory: {root}")
        return

    runs = _cached_discover(str(root.resolve()))
    if not runs:
        st.info(
            "No drbode-eval artifacts found. The viewer looks recursively for "
            "metrics.json, predictions.jsonl, or config.resolved.json."
        )
        return

    inventory = _cached_inventory(str(Path("models.yaml").expanduser()))
    groups = group_by_model(runs)

    st.subheader(f"Leaderboard ({len(groups)} modelo{'s' if len(groups) != 1 else ''})")
    st.caption(
        "Primary metric per dataset is the greedy-decode run. Select a model "
        "below to see the full breakdown, including any other decode "
        "configurations found."
    )
    board = leaderboard_dataframe(groups, inventory)
    st.dataframe(
        board.drop(columns=["model_id"]),
        width="stretch",
        hide_index=True,
        column_config=_leaderboard_column_config(board),
    )
    _render_comparison(board)

    st.subheader("Model detail")
    model_ids = sorted(groups)
    selected_model = st.selectbox(
        "Select a model",
        model_ids,
        format_func=lambda model_id: model_display_name(model_id, inventory),
        key="selected_model",
    )
    significance = _cached_significance(str(root.resolve()), selected_model)
    _render_model_detail(groups[selected_model], inventory, significance)


@st.cache_data(show_spinner=False)
def _cached_discover(root: str) -> list[EvaluationRun]:
    return discover_runs(Path(root))


@st.cache_data(show_spinner=False)
def _cached_inventory(path: str) -> dict[str, dict[str, Any]]:
    return read_model_inventory(Path(path))


@st.cache_data(show_spinner=False)
def _cached_significance(root: str, model_id: str) -> dict[str, dict[str, Any]]:
    return load_significance_report(Path(root), model_id)


@st.cache_data(show_spinner=False)
def _cached_predictions(directory: str, root: str) -> list[dict[str, Any]]:
    return load_predictions(EvaluationRun(Path(directory), Path(root), {}, {}))


@st.cache_data(show_spinner=False)
def _cached_judge_details(directory: str, root: str) -> list[dict[str, Any]]:
    return load_judge_details(EvaluationRun(Path(directory), Path(root), {}, {}))


def _leaderboard_column_config(board: pd.DataFrame) -> dict[str, Any]:
    numeric_columns = [
        column
        for column in board.columns
        if column not in ("model_id", "model", "datasets")
    ]
    return {
        column: st.column_config.NumberColumn(format="%.3f")
        for column in numeric_columns
    }


def _render_comparison(board: pd.DataFrame) -> None:
    excluded = ("model_id", "model", "datasets")
    numeric = [
        column
        for column in board.columns
        if column not in excluded and board[column].notna().any()
    ]
    if not numeric:
        return
    st.subheader("Comparison")
    metric = st.selectbox("Metric", numeric, key="comparison_metric")
    chart = board.dropna(subset=[metric]).set_index("model")[[metric]]
    if not chart.empty:
        st.bar_chart(chart)


def _render_model_detail(
    group: ModelGroup,
    inventory: dict[str, dict[str, Any]],
    significance: dict[str, dict[str, Any]],
) -> None:
    display_name = model_display_name(group.model_id, inventory)
    st.markdown(f"### {display_name}")
    if display_name != group.model_id:
        st.caption(f"Model id: `{group.model_id}`")
    base_id = model_base_id(group.model_id, inventory)
    if base_id:
        base_display = model_display_name(base_id, inventory)
        st.caption(f"Base model: {base_display} (`{base_id}`)")

    seen_dataset_slugs: set[str] = set()
    for leaderboard_key, title, _metric_kind in LEADERBOARD_SPEC:
        if leaderboard_key == "mmlu":
            subset_slugs = sorted(
                slug for slug in group.datasets if slug.startswith("mmlu")
            )
            seen_dataset_slugs.update(subset_slugs)
            subset_results = [group.datasets[slug] for slug in subset_slugs]
            _render_dataset_section(title, subset_results, significance)
            continue
        results = group.datasets.get(leaderboard_key)
        seen_dataset_slugs.add(leaderboard_key)
        _render_dataset_section(title, [results] if results else [], significance)

    other_datasets = [
        results
        for slug, results in sorted(group.datasets.items())
        if slug not in seen_dataset_slugs
    ]
    if other_datasets:
        with st.expander(f"Other datasets ({len(other_datasets)})"):
            for results in other_datasets:
                st.markdown(f"#### {results.label}")
                _render_dataset_results(results, significance.get(results.key))


def _render_dataset_section(
    title: str,
    dataset_results: list[DatasetResults],
    significance: dict[str, dict[str, Any]],
) -> None:
    st.markdown(f"#### {title}")
    dataset_results = [results for results in dataset_results if results is not None]
    if not dataset_results:
        st.caption("No results found for this dataset yet.")
        return
    if len(dataset_results) == 1:
        only = dataset_results[0]
        _render_dataset_results(only, significance.get(only.key))
        return
    for results in dataset_results:
        st.markdown(f"**{results.label}**")
        _render_dataset_results(results, significance.get(results.key))


def _render_dataset_results(
    results: DatasetResults, comparison: dict[str, Any] | None
) -> None:
    if results.primary is None:
        st.caption("No greedy run found for this dataset.")
    else:
        _render_run_block(results.primary)
        if comparison is not None:
            _render_significance_caption(comparison)

    if results.others:
        with st.expander(f"Other configurations ({len(results.others)})"):
            for run in results.others:
                st.markdown(f"**{run.decode_label}** — `{run.relative_path}`")
                _render_run_block(run)
                st.divider()


def _render_significance_caption(comparison: dict[str, Any]) -> None:
    diff_pp = comparison.get("difference_pp")
    p_raw = comparison.get("mcnemar_p_raw")
    if diff_pp is None or p_raw is None:
        return
    p_holm = comparison.get("mcnemar_p_holm")
    holm_part = f", Holm p={p_holm:.3g}" if p_holm is not None else ""
    marker = " — significant" if comparison.get("significant_holm_0_05") else ""
    st.caption(
        f"vs base `{comparison.get('model_a')}`: {diff_pp:+.1f} pp "
        f"(McNemar p={p_raw:.3g}{holm_part}{marker})"
    )


def _render_run_block(run: EvaluationRun) -> None:
    if run.metrics:
        _render_metrics(run)
    else:
        st.warning("This run has predictions/configuration but no metrics.json yet.")

    with st.expander(
        "Resolved configuration and provenance", key=f"config-{run.relative_path}"
    ):
        st.json(run.config or {"message": "config.resolved.json is not available"})
        provenance = run.directory / "provenance.json"
        if provenance.is_file():
            st.json(_read_json(provenance))

    _render_predictions(run)


def _render_metrics(run: EvaluationRun) -> None:
    metrics = run.metrics
    if run.task_type == "mcqa":
        cols = st.columns(4)
        cols[0].metric("Accuracy", _format_percentage(metrics.get("accuracy")))
        cols[1].metric(
            "Correct",
            _format_count(metrics.get("n_correct"), metrics.get("n_evaluated")),
        )
        cols[2].metric("Evaluated", metrics.get("n_evaluated", 0))
        cols[3].metric("Generation errors", metrics.get("errors", 0))
        _render_mcqa_details(metrics)
        return

    cols = st.columns(4)
    cols[0].metric("BLEU", _format_number(metrics.get("bleu")))
    cols[1].metric("BERTScore F1", _format_number(metrics.get("bertscore_f1_mean")))
    cols[2].metric("chrF", _format_number(metrics.get("chrf")))
    cols[3].metric("Evaluated", metrics.get("n_evaluated", 0))
    if run.task_type == "translation":
        extras = st.columns(2)
        extras[0].metric(
            "Negation accuracy",
            _format_percentage(metrics.get("negation_accuracy")),
        )
        extras[1].metric(
            "Numeric error rate",
            _format_percentage(metrics.get("numeric_error_rate")),
        )
    judge = metrics.get("judge")
    if isinstance(judge, dict):
        st.caption(
            "LLM judge: "
            f"pass rate {_format_percentage(judge.get('pass_rate'))} · "
            f"mean score {_format_number(judge.get('mean_score'))} · "
            f"scored {judge.get('n_scored', 0)} · failed {judge.get('n_failed', 0)}"
        )


def _render_mcqa_details(metrics: dict[str, Any]) -> None:
    per_run = metrics.get("per_run")
    if per_run:
        st.markdown("**Per-generation run**")
        st.dataframe(pd.DataFrame(per_run), width="stretch", hide_index=True)
    matrix = metrics.get("confusion_matrix")
    labels = metrics.get("confusion_matrix_labels")
    if matrix and labels:
        with st.expander("Confusion matrix"):
            st.dataframe(
                pd.DataFrame(matrix, index=labels, columns=labels),
                width="stretch",
            )


def _render_predictions(run: EvaluationRun) -> None:
    records = _cached_predictions(str(run.directory), str(run.root))
    if not records:
        st.info("No predictions.jsonl found for this run.")
        return
    st.subheader(f"Predictions ({len(records)})")
    dataframe = prediction_dataframe(records)
    incorrect_only = st.checkbox(
        "Show incorrect/error records only",
        key=f"incorrect-{run.relative_path}",
    )
    if incorrect_only:
        visible = dataframe[dataframe["status"].isin(["incorrect", "error"])]
    else:
        visible = dataframe
    st.dataframe(visible, width="stretch", hide_index=True)
    if visible.empty:
        return

    row_number = st.selectbox(
        "Inspect prediction row",
        visible["row"].tolist(),
        key=f"row-{run.relative_path}",
    )
    record = records[int(row_number)]
    _render_prediction_record(record, run)


def _render_prediction_record(record: dict[str, Any], run: EvaluationRun) -> None:
    metadata_value = record.get("metadata")
    metadata = metadata_value if isinstance(metadata_value, dict) else {}
    st.markdown("**Item**")
    question = metadata.get("question")
    source = metadata.get("source_text")
    if question:
        st.write(question)
    elif source:
        st.write(source)
    choices = metadata.get("choices")
    if isinstance(choices, dict):
        st.json(choices)

    cols = st.columns(2)
    cols[0].markdown("**Reference**")
    cols[0].write(record.get("reference") or "—")
    cols[1].markdown("**Model answer**")
    cols[1].write(record.get("parsed_output") or record.get("raw_output") or "—")
    if record.get("error"):
        st.error(str(record["error"]))
    record_id = record.get("record_id")
    with st.expander(
        "Prompt, raw output, and metadata",
        key=f"prompt-{run.relative_path}-{record_id}",
    ):
        st.code(record.get("prompt", ""), language=None)
        st.markdown("**Raw output**")
        st.code(record.get("raw_output", ""), language=None)
        st.json(metadata)

    details = _cached_judge_details(str(run.directory), str(run.root))
    matching = [
        detail
        for detail in details
        if str(detail.get("record_id")) == str(record.get("record_id"))
        and detail.get("run_index") == record.get("run_index")
    ]
    if matching:
        st.markdown("**LLM judge result**")
        st.json(matching[0])


def _format_percentage(value: Any) -> str:
    return "—" if value is None else f"{float(value):.1%}"


def _format_number(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f}"


def _format_count(value: Any, total: Any) -> str:
    if value is None:
        return "—"
    total_label = total if total is not None else "—"
    return f"{value} / {total_label}"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        return content if isinstance(content, dict) else {}
    except (OSError, ValueError):
        return {}


if __name__ == "__main__":
    main()
