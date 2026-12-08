from __future__ import annotations

from typing import Literal

from modelyard.schemas.common import ResponseModel

__all__ = ["Model", "ModelList"]


class Model(ResponseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str


class ModelList(ResponseModel):
    object: Literal["list"] = "list"
    data: list[Model]
