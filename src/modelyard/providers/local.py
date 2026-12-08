from __future__ import annotations

import base64
import math
import struct
import threading
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from pathlib import Path

from modelyard.config import LocalSettings, ModelPrice
from modelyard.core.context import fit_prompt, resolve_max_tokens
from modelyard.core.engine import (
    Generation,
    GenerationDelta,
    InferenceEngine,
    PromptSegment,
    SamplingParams,
    StopReason,
)
from modelyard.core.grammar import output_instruction, response_schema, schema_to_grammar
from modelyard.core.pool import ModelPool, SpecFactory
from modelyard.core.templates import TemplateMessage, render_chat, select_template
from modelyard.core.tools import (
    ToolPlan,
    parse_tool_output,
    plan_tools,
    to_template_messages,
    tool_grammar,
)
from modelyard.exceptions import ModelyardError, UnsupportedFeatureError, ValidationError
from modelyard.models.manager import ModelManager
from modelyard.providers.base import Provider, ProviderCapabilities
from modelyard.schemas.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionRequest,
    Choice,
    ChoiceDelta,
    ChunkChoice,
    FinishReason,
    ToolCallDelta,
    ToolCallFunctionDelta,
)
from modelyard.schemas.common import RequestLimits, StopSequences, Usage, new_id, unix_time
from modelyard.schemas.completions import Completion, CompletionChoice, CompletionRequest
from modelyard.schemas.embeddings import (
    CreateEmbeddingResponse,
    Embedding,
    EmbeddingRequest,
    EmbeddingUsage,
)
from modelyard.schemas.models import Model
from modelyard.utils.asyncio import iterate_in_thread, run_blocking, run_with_deadline

__all__ = ["LocalProvider"]

_DEFAULT_TEMPERATURE = 0.8
_DEFAULT_TOP_P = 0.95
_FREE = ModelPrice(input_per_million=0.0, output_per_million=0.0)


@dataclass(frozen=True, slots=True)
class _ChatPrompt:
    tokens: list[int]
    params: SamplingParams
    plan: ToolPlan


def _stops(stop: StopSequences) -> tuple[str, ...]:
    if stop is None:
        return ()
    return (stop,) if isinstance(stop, str) else tuple(stop)


def _sampling(
    request: ChatCompletionRequest | CompletionRequest,
    max_tokens: int,
    stops: Sequence[str],
    grammar: str | None,
) -> SamplingParams:
    return SamplingParams(
        max_tokens=max_tokens,
        temperature=request.temperature
        if request.temperature is not None
        else _DEFAULT_TEMPERATURE,
        top_p=request.top_p if request.top_p is not None else _DEFAULT_TOP_P,
        stop=tuple(dict.fromkeys(stops)),
        seed=request.seed,
        presence_penalty=request.presence_penalty or 0.0,
        frequency_penalty=request.frequency_penalty or 0.0,
        logit_bias={int(token): float(bias) for token, bias in (request.logit_bias or {}).items()}
        or None,
        grammar=grammar,
    )


def _seeded(params: SamplingParams, index: int) -> SamplingParams:
    return (
        params if params.seed is None or index == 0 else replace(params, seed=params.seed + index)
    )


def _usage(prompt: int, completion: int) -> Usage:
    return Usage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


def _fit_dimensions(vector: list[float], dimensions: int | None) -> list[float]:
    if dimensions is None:
        return vector
    if dimensions > len(vector):
        raise ValidationError(
            f"dimensions must be at most {len(vector)} for this model.", param="dimensions"
        )
    truncated = vector[:dimensions]
    norm = math.sqrt(sum(value * value for value in truncated)) or 1.0
    return [value / norm for value in truncated]


def _encode(vector: list[float], encoding: str) -> list[float] | str:
    if encoding == "base64":
        return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
    return vector


class LocalProvider(Provider):
    capabilities = ProviderCapabilities(chat=True, completions=True, embeddings=True)
    is_local = True

    def __init__(
        self,
        manager: ModelManager,
        pool: ModelPool,
        settings: LocalSettings,
        limits: RequestLimits,
        executor: Executor,
        *,
        allow_pull: bool,
        name: str = "local",
    ):
        super().__init__(name)
        self._manager = manager
        self._pool = pool
        self._settings = settings
        self._limits = limits
        self._executor = executor
        self._allow_pull = allow_pull

    def price(self, model: str) -> ModelPrice | None:  # noqa: ARG002
        return _FREE

    async def serves(self, model: str) -> bool:
        return await run_blocking(self._executor, self._serves_sync, model)

    def _serves_sync(self, model: str) -> bool:
        try:
            if self._manager.find_local(model) is not None:
                return True
            return self._allow_pull and self._manager.spec_for(model) is not None
        except ModelyardError:
            return False

    async def _path(self, model: str) -> Path:
        return await run_blocking(
            self._executor, self._manager.resolve_path, model, allow_pull=self._allow_pull
        )

    def _engine(self, model: str, path: Path, *, embedding: bool) -> tuple[str, SpecFactory]:
        key = f"{path}#embedding" if embedding else str(path)
        return key, lambda: self._manager.engine_spec(model, path, embedding=embedding)

    def _chat_prompt(
        self, engine: InferenceEngine, request: ChatCompletionRequest, model: str
    ) -> _ChatPrompt:
        if request.logprobs or request.top_logprobs:
            raise UnsupportedFeatureError("Local models do not return logprobs.", param="logprobs")
        plan = plan_tools(request.tools, request.tool_choice, request.parallel_tool_calls)
        schema = response_schema(request.response_format)
        messages = to_template_messages(
            request.messages, plan, output_instruction(request.response_format)
        )
        spec = self._manager.spec_for(model)
        fallback = (
            spec.chat_format if spec is not None and engine.metadata.chat_template is None else None
        )
        template = select_template(engine.metadata, self._settings.chat_format or fallback)
        eos = engine.special_tokens[0] if engine.special_tokens else ""
        used = [template]

        def render(items: Sequence[TemplateMessage]) -> list[int]:
            segments, used[0] = render_chat(
                template, items, metadata=engine.metadata, eos_token=eos
            )
            return engine.tokenize(segments)

        fitted = fit_prompt(
            messages,
            render,
            context_size=engine.spec.context_size,
            requested_max_tokens=request.requested_max_tokens,
            ceiling=self._limits.max_tokens,
            strategy=self._settings.truncation,
        )
        grammar = (
            tool_grammar(plan, schema)
            if plan.active
            else (schema_to_grammar(schema) if schema else None)
        )
        stops = [*_stops(request.stop), *used[0].stop, *engine.special_tokens]
        return _ChatPrompt(
            fitted.tokens, _sampling(request, fitted.max_tokens, stops, grammar), plan
        )

    def _choice(self, index: int, generation: Generation, plan: ToolPlan) -> Choice:
        parsed = parse_tool_output(generation.text, plan)
        finish: FinishReason = "tool_calls" if parsed.tool_calls else generation.finish_reason
        message = ChatCompletionMessage(
            content=parsed.content, tool_calls=parsed.tool_calls or None
        )
        return Choice(index=index, message=message, finish_reason=finish)

    def _generate_choices(
        self, engine: InferenceEngine, prompt: _ChatPrompt, count: int, cancel: threading.Event
    ) -> tuple[list[Choice], int]:
        choices: list[Choice] = []
        completion = 0
        for index in range(count):
            if cancel.is_set():
                break
            generation = engine.generate(prompt.tokens, _seeded(prompt.params, index), cancel)
            completion += generation.completion_tokens
            choices.append(self._choice(index, generation, prompt.plan))
        return choices, completion

    async def chat(self, request: ChatCompletionRequest, model: str) -> ChatCompletion:
        path = await self._path(model)
        key, spec_factory = self._engine(model, path, embedding=False)
        async with self._pool.acquire(key, spec_factory) as engine:
            prompt = await run_blocking(self._executor, self._chat_prompt, engine, request, model)
            choices, completion = await run_with_deadline(
                self._executor,
                lambda cancel: self._generate_choices(engine, prompt, request.n, cancel),
                self._settings.generation_timeout,
            )
        return ChatCompletion(
            id=new_id("chatcmpl"),
            created=unix_time(),
            model=model,
            choices=choices,
            usage=_usage(len(prompt.tokens), completion),
            system_fingerprint=f"modelyard-local-{path.stem[:32]}",
        )

    async def stream_chat(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[ChatCompletionChunk]:
        if request.n != 1:
            raise UnsupportedFeatureError(
                "Streaming with n > 1 is not supported locally.", param="n"
            )
        path = await self._path(model)
        key, spec_factory = self._engine(model, path, embedding=False)
        completion_id, created = new_id("chatcmpl"), unix_time()

        def chunk(
            delta: ChoiceDelta, finish: FinishReason | None = None, usage: Usage | None = None
        ) -> ChatCompletionChunk:
            choices = [] if usage else [ChunkChoice(index=0, delta=delta, finish_reason=finish)]
            return ChatCompletionChunk(
                id=completion_id, created=created, model=model, choices=choices, usage=usage
            )

        async with self._pool.acquire(key, spec_factory) as engine:
            prompt = await run_blocking(self._executor, self._chat_prompt, engine, request, model)
            yield chunk(ChoiceDelta(role="assistant", content=""))
            buffered: list[str] = []
            final = GenerationDelta(text="", finish_reason="stop")
            deltas = iterate_in_thread(
                self._executor,
                lambda cancel: engine.stream(prompt.tokens, prompt.params, cancel),
                time_limit=self._settings.generation_timeout,
            )
            async for delta in deltas:
                if delta.finish_reason is not None:
                    final = delta
                elif prompt.plan.active:
                    buffered.append(delta.text)
                elif delta.text:
                    yield chunk(ChoiceDelta(content=delta.text))
            stop_reason: StopReason = final.finish_reason or "stop"
            finish: FinishReason = stop_reason
            if prompt.plan.active:
                generation = Generation("".join(buffered), stop_reason, 0, 0)
                choice = self._choice(0, generation, prompt.plan)
                yield chunk(self._delta_from(choice))
                finish = choice.finish_reason or finish
            yield chunk(ChoiceDelta(), finish)
            if request.stream_options and request.stream_options.include_usage:
                yield chunk(
                    ChoiceDelta(), usage=_usage(len(prompt.tokens), final.completion_tokens)
                )

    @staticmethod
    def _delta_from(choice: Choice) -> ChoiceDelta:
        calls = [
            ToolCallDelta(
                index=index,
                id=call.id,
                type="function",
                function=ToolCallFunctionDelta(
                    name=call.function.name, arguments=call.function.arguments
                ),
            )
            for index, call in enumerate(choice.message.tool_calls or [])
        ]
        return ChoiceDelta(content=choice.message.content, tool_calls=calls or None)

    def _completion_tokens(
        self, engine: InferenceEngine, prompt: str, request: CompletionRequest
    ) -> tuple[list[int], int]:
        tokens = engine.tokenize([PromptSegment(prompt, trusted=False)])
        budget = resolve_max_tokens(
            len(tokens), request.max_tokens, engine.spec.context_size, self._limits.max_tokens
        )
        return tokens, budget

    def _run_completions(
        self, engine: InferenceEngine, request: CompletionRequest, cancel: threading.Event
    ) -> tuple[list[CompletionChoice], int, int]:
        choices: list[CompletionChoice] = []
        prompt_total = completion_total = 0
        for prompt_index, prompt in enumerate(request.prompts):
            tokens, budget = self._completion_tokens(engine, prompt, request)
            prompt_total += len(tokens)
            params = _sampling(
                request, budget, [*_stops(request.stop), *engine.special_tokens], None
            )
            for sample in range(request.n):
                if cancel.is_set():
                    return choices, prompt_total, completion_total
                generation = engine.generate(tokens, _seeded(params, sample), cancel)
                completion_total += generation.completion_tokens
                text = prompt + generation.text if request.echo else generation.text
                index = prompt_index * request.n + sample
                choices.append(
                    CompletionChoice(text=text, index=index, finish_reason=generation.finish_reason)
                )
        return choices, prompt_total, completion_total

    def _check_completion(self, request: CompletionRequest) -> None:
        if request.suffix is not None:
            raise UnsupportedFeatureError(
                "suffix is not supported by local models.", param="suffix"
            )
        if request.logprobs:
            raise UnsupportedFeatureError("Local models do not return logprobs.", param="logprobs")

    async def complete(self, request: CompletionRequest, model: str) -> Completion:
        self._check_completion(request)
        path = await self._path(model)
        key, spec_factory = self._engine(model, path, embedding=False)
        async with self._pool.acquire(key, spec_factory) as engine:
            choices, prompt_tokens, completion_tokens = await run_with_deadline(
                self._executor,
                lambda cancel: self._run_completions(engine, request, cancel),
                self._settings.generation_timeout,
            )
        return Completion(
            id=new_id("cmpl"),
            created=unix_time(),
            model=model,
            choices=choices,
            usage=_usage(prompt_tokens, completion_tokens),
        )

    async def stream_complete(
        self, request: CompletionRequest, model: str
    ) -> AsyncIterator[Completion]:
        self._check_completion(request)
        if len(request.prompts) != 1 or request.n != 1:
            raise UnsupportedFeatureError(
                "Streaming supports a single prompt with n = 1.", param="prompt"
            )
        path = await self._path(model)
        key, spec_factory = self._engine(model, path, embedding=False)
        completion_id, created = new_id("cmpl"), unix_time()

        def chunk(
            text: str, finish: StopReason | None = None, usage: Usage | None = None
        ) -> Completion:
            choices = [] if usage else [CompletionChoice(text=text, index=0, finish_reason=finish)]
            return Completion(
                id=completion_id, created=created, model=model, choices=choices, usage=usage
            )

        async with self._pool.acquire(key, spec_factory) as engine:
            prompt = request.prompts[0]
            tokens, budget = await run_blocking(
                self._executor, self._completion_tokens, engine, prompt, request
            )
            params = _sampling(
                request, budget, [*_stops(request.stop), *engine.special_tokens], None
            )
            if request.echo:
                yield chunk(prompt)
            final = GenerationDelta(text="", finish_reason="stop")
            deltas = iterate_in_thread(
                self._executor,
                lambda cancel: engine.stream(tokens, params, cancel),
                time_limit=self._settings.generation_timeout,
            )
            async for delta in deltas:
                if delta.finish_reason is not None:
                    final = delta
                elif delta.text:
                    yield chunk(delta.text)
            yield chunk("", final.finish_reason)
            if request.stream_options and request.stream_options.include_usage:
                yield chunk("", usage=_usage(len(tokens), final.completion_tokens))

    async def embed(self, request: EmbeddingRequest, model: str) -> CreateEmbeddingResponse:
        path = await self._path(model)
        key, spec_factory = self._engine(model, path, embedding=True)
        async with self._pool.acquire(key, spec_factory) as engine:
            result = await run_with_deadline(
                self._executor,
                lambda _cancel: engine.embed(request.inputs),
                self._settings.generation_timeout,
            )
        data = [
            Embedding(
                index=index,
                embedding=_encode(
                    _fit_dimensions(vector, request.dimensions), request.encoding_format
                ),
            )
            for index, vector in enumerate(result.vectors)
        ]
        usage = EmbeddingUsage(
            prompt_tokens=result.prompt_tokens, total_tokens=result.prompt_tokens
        )
        return CreateEmbeddingResponse(data=data, model=model, usage=usage)

    def _model_entries(self) -> dict[str, int]:
        names: dict[str, int] = {}
        for item in self._manager.list_local():
            created = int(item.path.stat().st_mtime)
            names.setdefault(item.name, created)
            if item.alias is not None:
                names.setdefault(item.alias, created)
        return names

    async def list_models(self) -> list[Model]:
        names = await run_blocking(self._executor, self._model_entries)
        return [
            Model(id=name, created=created, owned_by=self.name)
            for name, created in sorted(names.items())
        ]

    async def unload(self, model: str) -> bool:
        path = await self._path(model)
        return await self._pool.unload(str(path)) | await self._pool.unload(f"{path}#embedding")
