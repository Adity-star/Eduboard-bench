import re

def normalize_text(value: str) -> str:
    """Normalize text for comparison."""

    value = value.lower()
    value = value.replace("×", "x")
    value = value.replace("−", "-")
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9+\-*/=.%°² ]", "", value)

    return value.strip()