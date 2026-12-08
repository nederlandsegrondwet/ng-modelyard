from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal, Self

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from modelyard.exceptions import ConfigError, PathSecurityError
from modelyard.schemas.common import ModelId
from modelyard.security.paths import validate_model_id

__all__ = [
    "BITS_PER_WEIGHT",
    "ModelReference",
    "ModelRegistry",
    "ModelSpec",
    "parse_reference",
]

BITS_PER_WEIGHT: Final[Mapping[str, float]] = {
    "Q2_K": 3.0,
    "Q3_K_M": 3.9,
    "Q4_K_M": 4.85,
    "Q5_K_M": 5.7,
    "Q6_K": 6.6,
    "Q8_0": 8.5,
    "F16": 16.0,
}
MAX_REGISTRY_BYTES: Final = 256 * 1024
_REPO_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,95}/[A-Za-z0-9][A-Za-z0-9._\-]{0,95}$"
_FILENAME_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,199}\.gguf$"
_QUANT_PATTERN: Final = re.compile(
    r"^(I?Q[0-9]_[A-Z0-9_]+|Q[0-9]_[0-9K]|F16|F32|BF16)$", re.IGNORECASE
)

RepoId = Annotated[str, Field(pattern=_REPO_PATTERN)]
GgufFilename = Annotated[str, Field(pattern=_FILENAME_PATTERN)]


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    alias: ModelId
    repo_id: RepoId
    files: dict[str, GgufFilename] = Field(min_length=1)
    default_quantization: str
    parameters_billion: float = Field(gt=0, le=2000)
    context_length: int = Field(ge=256, le=10_485_760)
    chat_format: str | None = None
    embedding: bool = False
    query_prefix: str = Field(default="", max_length=128)
    document_prefix: str = Field(default="", max_length=128)
    description: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _check_default(self) -> Self:
        if self.default_quantization not in self.files:
            raise ValueError("default_quantization must be one of the listed files")
        return self

    def filename(self, quantization: str | None) -> str:
        quant = (quantization or self.default_quantization).upper()
        for name, filename in self.files.items():
            if name.upper() == quant:
                return filename
        raise PathSecurityError(
            f"Model '{self.alias}' has no {quant} file. Available: {', '.join(self.files)}."
        )

    def estimated_bytes(self, quantization: str) -> int:
        bits = BITS_PER_WEIGHT.get(quantization.upper(), 8.5)
        return int(self.parameters_billion * 1e9 * bits / 8)


def _files(template: str, quants: Iterable[str]) -> dict[str, str]:
    return {quant: template.format(quant=quant) for quant in quants}


_STANDARD: Final = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")


def _builtin_specs() -> list[ModelSpec]:
    bartowski = "bartowski"
    return [
        ModelSpec(
            alias="llama-3.2-1b",
            repo_id=f"{bartowski}/Llama-3.2-1B-Instruct-GGUF",
            files=_files("Llama-3.2-1B-Instruct-{quant}.gguf", _STANDARD),
            default_quantization="Q8_0",
            parameters_billion=1.24,
            context_length=131_072,
            chat_format="llama3",
            description="Meta Llama 3.2 1B Instruct",
        ),
        ModelSpec(
            alias="llama-3.2-3b",
            repo_id=f"{bartowski}/Llama-3.2-3B-Instruct-GGUF",
            files=_files("Llama-3.2-3B-Instruct-{quant}.gguf", _STANDARD),
            default_quantization="Q4_K_M",
            parameters_billion=3.21,
            context_length=131_072,
            chat_format="llama3",
            description="Meta Llama 3.2 3B Instruct",
        ),
        ModelSpec(
            alias="llama-3.1-8b",
            repo_id=f"{bartowski}/Meta-Llama-3.1-8B-Instruct-GGUF",
            files=_files("Meta-Llama-3.1-8B-Instruct-{quant}.gguf", _STANDARD),
            default_quantization="Q4_K_M",
            parameters_billion=8.03,
            context_length=131_072,
            chat_format="llama3",
            description="Meta Llama 3.1 8B Instruct",
        ),
        ModelSpec(
            alias="llama-3-8b",
            repo_id=f"{bartowski}/Meta-Llama-3-8B-Instruct-GGUF",
            files=_files("Meta-Llama-3-8B-Instruct-{quant}.gguf", _STANDARD),
            default_quantization="Q4_K_M",
            parameters_billion=8.03,
            context_length=8192,
            chat_format="llama3",
            description="Meta Llama 3 8B Instruct",
        ),
        ModelSpec(
            alias="qwen2.5-0.5b",
            repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            files={
                "Q4_K_M": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
                "Q8_0": "qwen2.5-0.5b-instruct-q8_0.gguf",
            },
            default_quantization="Q8_0",
            parameters_billion=0.49,
            context_length=32_768,
            chat_format="chatml",
            description="Qwen 2.5 0.5B Instruct (tiny, great for testing)",
        ),
        ModelSpec(
            alias="qwen2.5-1.5b",
            repo_id=f"{bartowski}/Qwen2.5-1.5B-Instruct-GGUF",
            files=_files("Qwen2.5-1.5B-Instruct-{quant}.gguf", _STANDARD),
            default_quantization="Q6_K",
            parameters_billion=1.54,
            context_length=32_768,
            chat_format="chatml",
            description="Qwen 2.5 1.5B Instruct",
        ),
        ModelSpec(
            alias="qwen2.5-7b",
            repo_id=f"{bartowski}/Qwen2.5-7B-Instruct-GGUF",
            files=_files("Qwen2.5-7B-Instruct-{quant}.gguf", _STANDARD),
            default_quantization="Q4_K_M",
            parameters_billion=7.62,
            context_length=32_768,
            chat_format="chatml",
            description="Qwen 2.5 7B Instruct",
        ),
        ModelSpec(
            alias="mistral-7b",
            repo_id=f"{bartowski}/Mistral-7B-Instruct-v0.3-GGUF",
            files=_files("Mistral-7B-Instruct-v0.3-{quant}.gguf", _STANDARD),
            default_quantization="Q4_K_M",
            parameters_billion=7.25,
            context_length=32_768,
            chat_format="mistral",
            description="Mistral 7B Instruct v0.3",
        ),
        ModelSpec(
            alias="phi-3.5-mini",
            repo_id=f"{bartowski}/Phi-3.5-mini-instruct-GGUF",
            files=_files("Phi-3.5-mini-instruct-{quant}.gguf", _STANDARD),
            default_quantization="Q4_K_M",
            parameters_billion=3.82,
            context_length=131_072,
            chat_format="phi3",
            description="Microsoft Phi 3.5 mini Instruct",
        ),
        ModelSpec(
            alias="gemma-2-2b",
            repo_id=f"{bartowski}/gemma-2-2b-it-GGUF",
            files=_files("gemma-2-2b-it-{quant}.gguf", _STANDARD),
            default_quantization="Q6_K",
            parameters_billion=2.61,
            context_length=8192,
            chat_format="gemma",
            description="Google Gemma 2 2B Instruct",
        ),
        ModelSpec(
            alias="gemma-2-9b",
            repo_id=f"{bartowski}/gemma-2-9b-it-GGUF",
            files=_files("gemma-2-9b-it-{quant}.gguf", ("Q4_K_M", "Q5_K_M", "Q6_K")),
            default_quantization="Q4_K_M",
            parameters_billion=9.24,
            context_length=8192,
            chat_format="gemma",
            description="Google Gemma 2 9B Instruct",
        ),
        ModelSpec(
            alias="nomic-embed-text-v1.5",
            repo_id="nomic-ai/nomic-embed-text-v1.5-GGUF",
            files=_files("nomic-embed-text-v1.5.{quant}.gguf", _STANDARD),
            default_quantization="Q8_0",
            parameters_billion=0.137,
            context_length=8192,
            embedding=True,
            query_prefix="search_query: ",
            document_prefix="search_document: ",
            description="Nomic Embed Text v1.5 (768 dimensions)",
        ),
        ModelSpec(
            alias="bge-small-en-v1.5",
            repo_id="CompendiumLabs/bge-small-en-v1.5-gguf",
            files={
                "Q4_K_M": "bge-small-en-v1.5-q4_k_m.gguf",
                "Q8_0": "bge-small-en-v1.5-q8_0.gguf",
                "F16": "bge-small-en-v1.5-f16.gguf",
            },
            default_quantization="F16",
            parameters_billion=0.033,
            context_length=512,
            embedding=True,
            query_prefix="Represent this sentence for searching relevant passages: ",
            description="BAAI bge-small-en v1.5 (384 dimensions)",
        ),
    ]


class _RegistryFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[ModelSpec] = Field(default_factory=list, max_length=1000)


class ModelRegistry:
    def __init__(self, specs: Iterable[ModelSpec] = ()):
        self._specs: dict[str, ModelSpec] = {}
        for spec in specs:
            self.register(spec)

    @classmethod
    def default(cls, extra_file: Path | None = None) -> ModelRegistry:
        registry = cls(_builtin_specs())
        if extra_file is not None:
            registry.load_file(extra_file)
        return registry

    def register(self, spec: ModelSpec) -> None:
        self._specs[spec.alias.lower()] = spec

    def get(self, alias: str) -> ModelSpec | None:
        return self._specs.get(alias.lower())

    def specs(self) -> list[ModelSpec]:
        return sorted(self._specs.values(), key=lambda spec: spec.alias)

    def find_by_file(self, repo_id: str, filename: str) -> ModelSpec | None:
        for spec in self._specs.values():
            if spec.repo_id == repo_id and filename in spec.files.values():
                return spec
        return None

    def load_file(self, path: Path) -> None:
        try:
            if path.stat().st_size > MAX_REGISTRY_BYTES:
                raise ConfigError(f"Registry file '{path}' exceeds {MAX_REGISTRY_BYTES} bytes.")
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            parsed = _RegistryFile.model_validate(data)
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
            raise ConfigError(f"Registry file '{path}' could not be read: {error}") from error
        except pydantic.ValidationError as error:
            raise ConfigError(
                f"Registry file '{path}' is invalid: {error.error_count()} errors."
            ) from error
        for spec in parsed.models:
            self.register(spec)


@dataclass(frozen=True, slots=True)
class ModelReference:
    kind: Literal["alias", "repo", "repo_file", "local"]
    name: str
    quantization: str | None = None
    filename: str | None = None


def _split_quant(model_id: str) -> tuple[str, str | None]:
    base, separator, suffix = model_id.rpartition(":")
    if separator and _QUANT_PATTERN.fullmatch(suffix):
        return base, suffix.upper()
    return model_id, None


def parse_reference(model_id: str, registry: ModelRegistry) -> ModelReference:
    validate_model_id(model_id)
    name, quant = _split_quant(model_id)
    if registry.get(name) is not None:
        return ModelReference("alias", name.lower(), quant)
    parts = name.split("/")
    if len(parts) == 3 and parts[2].lower().endswith(".gguf"):
        return ModelReference("repo_file", f"{parts[0]}/{parts[1]}", None, parts[2])
    if len(parts) == 2:
        return ModelReference("repo", name, quant)
    if len(parts) == 1:
        return ModelReference("local", name, quant)
    raise PathSecurityError(f"'{model_id}' is not a valid model reference.", param="model")
