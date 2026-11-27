from .gemini_judge import GeminiJudge
from .judge import BaseJudge, DummyJudge


JUDGES: dict[str, type[BaseJudge]] = {
    "dummy": DummyJudge,
    "gemini": GeminiJudge,
}


def get_judge(provider: str, **kwargs) -> BaseJudge:
    provider = provider.lower()

    if provider not in JUDGES:
        available = ", ".join(sorted(JUDGES))
        raise ValueError(
            f"Unknown judge provider: {provider}. Available: {available}"
        )

    judge_class = JUDGES[provider]
    return judge_class(**kwargs)