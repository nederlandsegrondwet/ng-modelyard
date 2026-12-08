from __future__ import annotations

import httpx

from modelyard.config import ProviderSettings
from modelyard.providers.base import ProviderCapabilities
from modelyard.providers.openai_compatible import OpenAICompatibleProvider

__all__ = ["OpenRouterProvider"]

_ATTRIBUTION_HEADERS = {"X-Title": "Modelyard"}


class OpenRouterProvider(OpenAICompatibleProvider):
    capabilities = ProviderCapabilities(chat=True, completions=True, embeddings=False)

    def __init__(self, name: str, settings: ProviderSettings, client: httpx.AsyncClient):
        headers = {**_ATTRIBUTION_HEADERS, **settings.extra_headers}
        super().__init__(name, settings.model_copy(update={"extra_headers": headers}), client)
