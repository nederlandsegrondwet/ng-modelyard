"""OpenAI-compatible model listing schemas."""

from __future__ import annotations

from typing import Literal

from modelyard.schemas.common import ResponseModel

__all__ = ["Model", "ModelList"]


class Model(ResponseModel):
    """A model available through Modelyard."""

    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str


class ModelList(ResponseModel):
    """Response body for ``GET /v1/models``."""

    object: Literal["list"] = "list"
    data: list[Model]
