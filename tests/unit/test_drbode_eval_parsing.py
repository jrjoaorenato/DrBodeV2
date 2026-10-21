from drbode_eval.generation.parsing import (
    negation_consistent,
    normalize_text,
    numeric_mismatch,
    parse_mcqa_answer,
)


def test_parse_mcqa_answer_finds_first_valid_choice() -> None:
    assert parse_mcqa_answer("Resposta: c", valid_choices="ABCDE") == "C"


def test_normalize_text_collapses_whitespace_and_case() -> None:
    assert normalize_text("  NÃO   Há  ") == "não há"


def test_translation_auxiliary_checks() -> None:
    assert negation_consistent("não há febre", "não existe febre")
    assert numeric_mismatch("dose 10 mg", "dose 20 mg")
