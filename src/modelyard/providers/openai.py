from __future__ import annotations

from modelyard.providers.base import ProviderCapabilities
from modelyard.providers.openai_compatible import OpenAICompatibleProvider

__all__ = ["OpenAIProvider"]


class OpenAIProvider(OpenAICompatibleProvider):
    capabilities = ProviderCapabilities(chat=True, completions=True, embeddings=True)
