"""Inference engine interface and the llama.cpp implementation.

Engines are synchronous and not thread-safe; callers run them in an executor and never share
one instance between concurrent requests (see :mod:`modelyard.core.pool`).
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from modelyard.exceptions import (
    ContextLengthExceededError,
    ModelLoadError,
    OptionalDependencyError,
    ValidationError,
)
from modelyard.models.gguf import ModelMetadata, metadata_from_mapping

__all__ = [
    "EmbeddingResult",
    "EngineFactory",
    "EngineSpec",
    "Generation",
    "GenerationDelta",
    "InferenceEngine",
    "LlamaCppEngine",
    "PromptSegment",
    "SamplingParams",
    "StopReason",
]

StopReason = Literal["stop", "length"]


@dataclass(frozen=True, slots=True)
class PromptSegment:
    """A piece of prompt text. Only ``trusted`` segments may produce special/control tokens."""

    text: str
    trusted: bool


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """Sampling configuration for one generation."""

    max_tokens: int
    temperature: float = 0.8
    top_p: float = 0.95
    stop: tuple[str, ...] = ()
    seed: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: Mapping[int, float] | None = None
    grammar: str | None = None


@dataclass(frozen=True, slots=True)
class Generation:
    """A finished generation."""

    text: str
    finish_reason: StopReason
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class GenerationDelta:
    """A streamed piece of a generation; the last one carries the finish reason and counts."""

    text: str
    finish_reason: StopReason | None = None
    completion_tokens: int = 0


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Embedding vectors with the number of tokens consumed."""

    vectors: list[list[float]]
    prompt_tokens: int


@dataclass(frozen=True, slots=True)
class EngineSpec:
    """Everything needed to load one model instance."""

    model_id: str
    path: Path
    context_size: int
    n_gpu_layers: int = 0
    threads: int | None = None
    batch_size: int = 512
    embedding: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


class InferenceEngine(ABC):
    """A loaded model that can tokenize, generate and embed."""

    @property
    @abstractmethod
    def spec(self) -> EngineSpec:
        """The spec this engine was loaded from."""

    @property
    @abstractmethod
    def metadata(self) -> ModelMetadata:
        """Model metadata (chat template, architecture, context length)."""

    @property
    @abstractmethod
    def special_tokens(self) -> tuple[str, ...]:
        """Text of the BOS/EOS/EOT tokens, used as additional stop sequences."""

    @abstractmethod
    def tokenize(self, segments: Sequence[PromptSegment], *, add_bos: bool = True) -> list[int]:
        """Tokenize segments; untrusted text never yields special tokens."""

    @abstractmethod
    def generate(
        self, tokens: list[int], params: SamplingParams, cancel: threading.Event
    ) -> Generation:
        """Generate a completion for ``tokens``; stops early when ``cancel`` is set."""

    @abstractmethod
    def stream(
        self, tokens: list[int], params: SamplingParams, cancel: threading.Event
    ) -> Iterator[GenerationDelta]:
        """Stream a completion for ``tokens``; stops early when ``cancel`` is set."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        """Return L2-normalized embeddings for ``texts``."""

    @abstractmethod
    def close(self) -> None:
        """Release native resources."""

    def count_tokens(self, text: str) -> int:
        """Count tokens of untrusted ``text`` without BOS."""
        return len(self.tokenize([PromptSegment(text, trusted=False)], add_bos=False))


EngineFactory = Callable[[EngineSpec], InferenceEngine]


def _import_llama_cpp() -> Any:
    try:
        import llama_cpp  # noqa: PLC0415
    except ImportError as error:
        raise OptionalDependencyError("llama-cpp-python", "local") from error
    return llama_cpp


def _finish_reason(value: object) -> StopReason:
    return "length" if value == "length" else "stop"


class LlamaCppEngine(InferenceEngine):
    """llama.cpp engine backed by ``llama_cpp.Llama``."""

    def __init__(self, spec: EngineSpec):
        self._llama_cpp = _import_llama_cpp()
        self._spec = spec
        try:
            self._llama = self._llama_cpp.Llama(
                model_path=str(spec.path),
                n_ctx=spec.context_size,
                n_gpu_layers=spec.n_gpu_layers,
                n_threads=spec.threads,
                n_batch=spec.batch_size,
                embedding=spec.embedding,
                verbose=False,
                **dict(spec.extra),
            )
        except (ValueError, RuntimeError, OSError) as error:
            raise ModelLoadError(f"Could not load model '{spec.model_id}': {error}") from error
        self._metadata = metadata_from_mapping(dict(self._llama.metadata))
        self._special = self._special_token_texts()

    def _special_token_texts(self) -> tuple[str, ...]:
        texts: list[str] = []
        for token in (self._llama.token_eos(), self._llama.token_bos()):
            if token >= 0:
                text = self._llama.detokenize([token], special=True).decode("utf-8", "ignore")
                if text and text not in texts:
                    texts.append(text)
        return tuple(texts)

    @property
    def spec(self) -> EngineSpec:
        """The spec this engine was loaded from."""
        return self._spec

    @property
    def metadata(self) -> ModelMetadata:
        """Model metadata read by llama.cpp."""
        return self._metadata

    @property
    def special_tokens(self) -> tuple[str, ...]:
        """Text of the BOS/EOS tokens."""
        return self._special

    def tokenize(self, segments: Sequence[PromptSegment], *, add_bos: bool = True) -> list[int]:
        """Tokenize segments; only trusted segments may contain special tokens."""
        tokens: list[int] = []
        for index, segment in enumerate(segments):
            tokens += self._llama.tokenize(
                segment.text.encode("utf-8"),
                add_bos=add_bos and index == 0,
                special=segment.trusted,
            )
        if add_bos and not segments:
            tokens = self._llama.tokenize(b"", add_bos=True, special=False)
        return tokens

    def _completion_kwargs(
        self, params: SamplingParams, cancel: threading.Event
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "stop": list(params.stop),
            "seed": params.seed,
            "presence_penalty": params.presence_penalty,
            "frequency_penalty": params.frequency_penalty,
            "logit_bias": dict(params.logit_bias) if params.logit_bias else None,
            "stopping_criteria": self._llama_cpp.StoppingCriteriaList(
                [lambda _ids, _logits: cancel.is_set()]
            ),
        }
        if params.grammar is not None:
            try:
                kwargs["grammar"] = self._llama_cpp.LlamaGrammar.from_string(
                    params.grammar, verbose=False
                )
            except ValueError as error:
                raise ValidationError(f"Invalid output grammar: {error}") from error
        return kwargs

    def _check_context(self, tokens: list[int], params: SamplingParams) -> None:
        if len(tokens) + params.max_tokens > self._spec.context_size:
            raise ContextLengthExceededError(
                f"Prompt ({len(tokens)} tokens) plus max_tokens ({params.max_tokens}) exceeds the "
                f"context window of {self._spec.context_size} tokens.",
                param="messages",
            )

    def generate(
        self, tokens: list[int], params: SamplingParams, cancel: threading.Event
    ) -> Generation:
        """Generate a completion for ``tokens``."""
        self._check_context(tokens, params)
        result = self._llama.create_completion(
            prompt=tokens, stream=False, **self._completion_kwargs(params, cancel)
        )
        choice = result["choices"][0]
        usage = result.get("usage") or {}
        return Generation(
            text=choice["text"],
            finish_reason=_finish_reason(choice.get("finish_reason")),
            prompt_tokens=int(usage.get("prompt_tokens", len(tokens))),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )

    def stream(
        self, tokens: list[int], params: SamplingParams, cancel: threading.Event
    ) -> Iterator[GenerationDelta]:
        """Stream a completion for ``tokens``."""
        self._check_context(tokens, params)
        chunks = self._llama.create_completion(
            prompt=tokens, stream=True, **self._completion_kwargs(params, cancel)
        )
        produced: list[str] = []
        finish: StopReason = "stop"
        for chunk in chunks:
            choice = chunk["choices"][0]
            text = choice.get("text") or ""
            if text:
                produced.append(text)
                yield GenerationDelta(text=text)
            if choice.get("finish_reason") is not None:
                finish = _finish_reason(choice["finish_reason"])
        completion = "".join(produced).encode("utf-8")
        count = len(self._llama.tokenize(completion, add_bos=False, special=True))
        yield GenerationDelta(text="", finish_reason=finish, completion_tokens=count)

    def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        """Return L2-normalized embeddings for ``texts``."""
        if not self._spec.embedding:
            raise ValidationError(f"Model '{self._spec.model_id}' was not loaded for embeddings.")
        vectors, count = self._llama.embed(list(texts), normalize=True, truncate=True, return_count=True)
        if vectors and isinstance(vectors[0], float):
            vectors = [vectors]
        return EmbeddingResult(vectors=[list(map(float, row)) for row in vectors], prompt_tokens=count)

    def close(self) -> None:
        """Release the llama.cpp context and model."""
        self._llama.close()
