from __future__ import annotations

from modelyard.providers.base import ProviderCapabilities
from modelyard.providers.openai_compatible import OpenAICompatibleProvider

__all__ = ["GroqProvider"]


class GroqProvider(OpenAICompatibleProvider):
    capabilities = ProviderCapabilities(chat=True, completions=False, embeddings=False)
