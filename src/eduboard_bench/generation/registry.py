from .base import BaseVideoGenerator
from .providers.dummy import DummyVideoGenerator
from .providers.kling import KlingVideoGenerator
from .providers.pika import PikaVideoGenerator
from .providers.replicate import ReplicateVideoGenerator
from .providers.runway import RunwayVideoGenerator


GENERATORS: dict[str, type[BaseVideoGenerator]] = {
    "dummy": DummyVideoGenerator,
    "kling": KlingVideoGenerator,
    "pika": PikaVideoGenerator,
    "replicate": ReplicateVideoGenerator,
    "runway": RunwayVideoGenerator,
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