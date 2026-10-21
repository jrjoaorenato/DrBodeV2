def extract_answer_from_text(text: str) -> str:
    """
    Helper to extract the answer (A, B, C) from generated text.
    """
    clean_text = text.strip()
    if not clean_text:
        return ""

    if clean_text in ["A", "B", "C", "D", "E"]:
        return clean_text

    for option in ["A", "B", "C", "D", "E"]:
        if clean_text.startswith(f"{option}") or f" {option}" in clean_text:
            return option

    first_word = clean_text.split()[0].strip(".,")
    if first_word in ["A", "B", "C", "D", "E"]:
        return first_word

    return clean_text
