from pathlib import Path

from drbode_eval.config import EvalRunConfig, JudgeConfig
from drbode_eval.evaluators.discursive import DiscursiveEvaluator
from drbode_eval.evaluators.mcqa import MCQAEvaluator
from drbode_eval.evaluators.translation import TranslationEvaluator
from drbode_eval.generation.runner import InferenceRunner
from drbode_eval.judges import Judge, build_judge


def run_evaluation(config: EvalRunConfig) -> Path:
    """Run generation and evaluation for one resolved configuration.

    Args:
        config: Validated evaluation configuration.

    Returns:
        Path to the generated metrics artifact.
    """
    predictions_path = InferenceRunner(config).run()
    metrics_path = config.output_dir / "metrics.json"
    if config.evaluation.task_type == "translation":
        TranslationEvaluator(
            bootstrap_samples=config.evaluation.bootstrap_samples,
            use_comet=config.evaluation.use_comet,
        ).evaluate(predictions_path, metrics_path)
    elif config.evaluation.task_type == "discursive":
        judge_cfg = config.evaluation.judge
        DiscursiveEvaluator(
            bootstrap_samples=config.evaluation.bootstrap_samples,
            bertscore_model=config.evaluation.bertscore_model,
            bertscore_layer=config.evaluation.bertscore_layer,
            bertscore_idf=config.evaluation.bertscore_idf,
            bertscore_max_length=config.evaluation.bertscore_max_length,
            judge=_build_judge(judge_cfg),
            judge_threshold=judge_cfg.threshold if judge_cfg else 0.5,
        ).evaluate(predictions_path, metrics_path)
    else:
        MCQAEvaluator(n_bins=config.evaluation.n_bins).evaluate(
            predictions_path,
            metrics_path,
        )
    return metrics_path


def _build_judge(judge_cfg: JudgeConfig | None) -> Judge | None:
    """Build a judge when one is configured and enabled."""
    if judge_cfg is None or not judge_cfg.enabled:
        return None
    return build_judge(judge_cfg)
