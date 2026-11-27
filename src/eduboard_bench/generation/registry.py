from .base import BaseVideoGenerator
from .providers.dummy import DummyVideoGenerator


GENERATORS: dict[str, type[BaseVideoGenerator]] = {
    "dummy": DummyVideoGenerator,
}


def get_generator(provider: str, **kwargs) -> BaseVideoGenerator:
    provider = provider.lower()

    if provider not in GENERATORS:
        available = ", ".join(sorted(GENERATORS))
        raise ValueError(
            f"Unknown video provider: {provider}. Available providers: {available}"
        )

    generator_class = GENERATORS[provider]
    return generator_class(**kwargs)