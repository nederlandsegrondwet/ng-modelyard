<p align="center">
  <img src="docs/assets/banner.svg" alt="Modelyard — Route every request to the right model, local or cloud." width="100%">
</p>

<h1 align="center">Modelyard</h1>

<p align="center"><strong>Route every request to the right model — local or cloud.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/modelyard/"><img src="https://img.shields.io/pypi/v/modelyard?color=6366f1&label=PyPI" alt="PyPI"></a>
  <a href="https://pypi.org/project/modelyard/"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab" alt="Python versions"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22d3ee" alt="License: MIT"></a>
  <a href="https://github.com/nederlandsegrondwet/ng-modelyard/actions/workflows/ci.yml"><img src="https://github.com/nederlandsegrondwet/ng-modelyard/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/nederlandsegrondwet/ng-modelyard"><img src="https://img.shields.io/codecov/c/github/nederlandsegrondwet/ng-modelyard?label=coverage" alt="Coverage"></a>
  <img src="https://img.shields.io/badge/types-mypy%20--strict-2a6db2" alt="mypy strict">
  <img src="https://img.shields.io/badge/lint-ruff-d7ff64" alt="ruff">
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-usage">Usage</a> ·
  <a href="#-openai-compatible-server">Server</a> ·
  <a href="#-routing--fallback">Routing</a> ·
  <a href="#-chat-with-your-documents-rag">RAG</a> ·
  <a href="#-security">Security</a> ·
  <a href="#-configuration-reference">Configuration</a> ·
  <a href="#-architecture">Architecture</a>
</p>

> [!NOTE]
> Modelyard is under active development towards its first release (v0.1.0). APIs may still change.
> Until the release is on PyPI, install from source (see [Quick start](#-quick-start)).

---

## ⚡ The 30-second pitch

Modelyard is a **local-first AI library and OpenAI-compatible API server**. Like a rail yard routes trains to the right track, Modelyard routes every request to the right model:

- **Run open models on your own machine** (GGUF via llama.cpp) from Python in three lines. Hardware is detected and the best quantization, GPU offload and context size are picked for you.
- **Serve them with an OpenAI-compatible API.** Any app built for the OpenAI SDK works by changing only `base_url`.
- **Mix in cloud providers** (OpenAI, Anthropic, Groq, OpenRouter or any OpenAI-compatible endpoint) with your own keys, with automatic fallback, retries and circuit breakers.
- **Chat with your documents fully offline** with built-in RAG and source citations.
- **Expose it safely.** Secure defaults, hashed API keys, rate limits, SSRF protection and secret redaction are on from the first run.

## 🤔 Why Modelyard?

| | llama.cpp directly | Plain OpenAI SDK | **Modelyard** |
|---|:---:|:---:|:---:|
| Run local GGUF models | ✅ | ❌ | ✅ |
| OpenAI-compatible API & SDK shapes | ➖ partial | ✅ cloud only | ✅ local **and** cloud |
| One API for OpenAI, Anthropic, Groq, OpenRouter, local | ❌ | ❌ | ✅ |
| Fallback chains, retries, circuit breaker | ❌ | ❌ | ✅ |
| Cheapest-first / fastest-first routing | ❌ | ❌ | ✅ |
| Structured output from Pydantic models on local models | ➖ manual grammars | ✅ cloud only | ✅ |
| Tool calling on local models | ➖ model-specific | ✅ cloud only | ✅ |
| Model downloads with SHA-256 verification & resume | ❌ | ❌ | ✅ |
| Automatic GPU layers / quantization / context sizing | ❌ | ❌ | ✅ |
| Offline RAG with citations | ❌ | ❌ | ✅ |
| Response cache, usage & cost tracking | ❌ | ❌ | ✅ |
| API keys, rate limits, request limits, SSRF guard | ❌ | ❌ | ✅ |

## 🚀 Quick start

```bash
pip install "modelyard[all]"
```

Before the first PyPI release, install from GitHub:

```bash
pip install "modelyard[all] @ git+https://github.com/nederlandsegrondwet/ng-modelyard"
```

Three lines to a local LLM. The model is downloaded on first use, its SHA-256 checksum is verified, and it's cached:

```python
from modelyard import Modelyard

yard = Modelyard()
print(yard.chat.completions.create(model="llama-3.2-3b", messages=[{"role": "user", "content": "Hi!"}]).choices[0].message.content)
```

Or from the terminal:

```bash
modelyard pull llama-3.2-3b     # download + verify
modelyard chat llama-3.2-3b     # interactive chat in your terminal
modelyard serve                 # OpenAI-compatible API on http://127.0.0.1:8000/v1
```

### Install extras

| Extra | Adds | Use it for |
|---|---|---|
| `modelyard[local]` | `llama-cpp-python`, `numpy` | Local GGUF inference |
| `modelyard[server]` | FastAPI, Uvicorn, Prometheus client | `modelyard serve` |
| `modelyard[rag]` | `pypdf`, `pathspec`, `numpy` | `KnowledgeBase`, `modelyard index` / `ask` |
| `modelyard[argon2]` | `argon2-cffi` | Argon2id hashing for server API keys (scrypt otherwise) |
| `modelyard[all]` | everything above | The full experience |

## 📖 Usage

### Chat

```python
from modelyard import Modelyard

yard = Modelyard()
completion = yard.chat.completions.create(
    model="llama-3.1-8b",
    messages=[
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Explain rail yards in one sentence."},
    ],
    temperature=0.3,
)
print(completion.choices[0].message.content)
print(completion.usage)
```

### Streaming

```python
for chunk in yard.chat.completions.create(
    model="llama-3.1-8b",
    messages=[{"role": "user", "content": "Write a haiku about trains."}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### Async

```python
import asyncio
from modelyard import AsyncModelyard

async def main() -> None:
    async with AsyncModelyard() as yard:
        stream = await yard.chat.completions.create(
            model="qwen2.5-7b",
            messages=[{"role": "user", "content": "Count to five."}],
            stream=True,
        )
        async for chunk in stream:
            print(chunk.choices[0].delta.content or "", end="")

asyncio.run(main())
```

### Structured output

Pass a Pydantic model as `response_format`. On local models the output is **constrained by a grammar** generated from the model's JSON schema, so it always parses. You get a validated instance back:

```python
from pydantic import BaseModel

class City(BaseModel):
    name: str
    country: str
    population: int

completion = yard.chat.completions.create(
    model="llama-3.1-8b",
    messages=[{"role": "user", "content": "Tell me about Amsterdam."}],
    response_format=City,
)
city = completion.choices[0].message.parsed
print(city.name, city.population)
```

Raw `{"type": "json_object"}` and `{"type": "json_schema", ...}` formats work too, exactly like the OpenAI API.

### Tool calling

The OpenAI `tools` / `tool_choice` format works with local and cloud models. **Modelyard never executes tools.** It returns the tool calls to you, and you decide what to run.

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

completion = yard.chat.completions.create(
    model="qwen2.5-7b",
    messages=[{"role": "user", "content": "Weather in Utrecht?"}],
    tools=tools,
    tool_choice="auto",
)
for call in completion.choices[0].message.tool_calls or []:
    print(call.function.name, call.function.arguments)
```

### Embeddings

```python
result = yard.embeddings.create(model="nomic-embed-text-v1.5", input=["first text", "second text"])
print(len(result.data[0].embedding))
```

### Managing models

```bash
modelyard list                         # downloaded models
modelyard pull qwen2.5-7b:Q5_K_M       # alias with explicit quantization
modelyard pull bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M   # any GGUF repo on Hugging Face
modelyard rm qwen2.5-7b
modelyard doctor                       # hardware report + recommended settings
```

Built-in aliases include `llama-3.2-1b`, `llama-3.2-3b`, `llama-3.1-8b`, `llama-3-8b`, `qwen2.5-0.5b`, `qwen2.5-1.5b`, `qwen2.5-7b`, `mistral-7b`, `phi-3.5-mini`, `gemma-2-2b`, `gemma-2-9b`, `nomic-embed-text-v1.5` and `bge-small-en-v1.5`. You can add your own in a registry YAML file (`hub.registry_file`).

## 🌐 OpenAI-compatible server

```bash
modelyard serve                          # http://127.0.0.1:8000
modelyard serve --config modelyard.yaml --port 9000
```

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | Chat completions (streaming via SSE) |
| `POST /v1/completions` | Legacy text completions |
| `POST /v1/embeddings` | Embeddings |
| `GET /v1/models` | Models available through all providers |
| `GET /health` | Liveness |
| `GET /ready` | Readiness (config loaded, providers initialised) |
| `GET /metrics` | Prometheus metrics |

Errors use the same JSON shape and status codes as OpenAI, so existing error handling keeps working.

### Use it with the official OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="mdy_...")  # any string if auth is off
reply = client.chat.completions.create(
    model="llama-3.1-8b",
    messages=[{"role": "user", "content": "Hello from the OpenAI SDK!"}],
)
print(reply.choices[0].message.content)
```

The same works for LangChain, LlamaIndex, the Vercel AI SDK, or `curl`: anything that accepts a custom OpenAI `base_url`.

### Exposing the server on your network

```bash
modelyard keys create my-laptop          # prints the key ONCE; only a salted hash is stored
MODELYARD_AUTH__ENABLED=true modelyard serve --host 0.0.0.0 --public
```

Binding to anything other than loopback **requires** `--public` **and** authentication. Running without auth on a public interface needs the explicit `--insecure-no-auth` flag, and Modelyard prints a warning.

## 🔀 Routing & fallback

Requests are routed by model name. Rules are matched top to bottom with glob patterns, and every rule has an ordered list of targets.

```yaml
# modelyard.yaml
providers:
  openai:
    type: openai
    api_key: ${OPENAI_API_KEY}          # references only; plaintext keys are rejected
    prices:
      gpt-4o-mini: { input_per_million: 0.15, output_per_million: 0.60 }
  anthropic:
    type: anthropic
    api_key: ${ANTHROPIC_API_KEY}
  groq:
    type: groq
    api_key: ${GROQ_API_KEY}
  ollama:
    type: openai_compatible
    base_url: http://localhost:11434/v1

routing:
  strategy: fallback                    # explicit | fallback | cheapest | fastest
  routes:
    - match: "smart"
      targets:
        - { provider: anthropic, model: claude-sonnet-4-5 }
        - { provider: openai, model: gpt-4o }
        - { provider: local, model: llama-3.1-8b }
    - match: "fast"
      strategy: fastest
      targets:
        - { provider: groq, model: llama-3.1-8b-instant }
        - { provider: local, model: llama-3.2-3b }
    - match: "gpt-*"
      targets:
        - { provider: openai }

retry:
  max_attempts: 3                       # exponential backoff with full jitter
circuit_breaker:
  failure_threshold: 5                  # skip a failing provider...
  cooldown_seconds: 30                  # ...for this long
```

- **explicit**: use only the first target.
- **fallback**: try targets in order; on failure, move to the next.
- **cheapest**: order targets by configured price (local models cost 0).
- **fastest**: order targets by measured latency (exponentially weighted average).

You can also address a provider directly as `provider/model`, for example `openai/gpt-4o-mini` or `openrouter/meta-llama/llama-3.1-70b-instruct`. With streaming, fallback happens transparently up to the first token.

## 💾 Caching, usage & cost

- **Response cache:** an in-memory LRU or a SQLite cache, keyed on a normalized hash of the request. It's scoped per API key by default, so cached answers never leak between tenants. Streaming requests and requests with a non-zero temperature are skipped unless you opt in (`cache.cache_nonzero_temperature`).
- **Usage tracking:** prompt and completion tokens plus cost, per API key and per provider, stored in SQLite and exported as Prometheus metrics.

## 📚 Chat with your documents (RAG)

```python
from modelyard import KnowledgeBase

kb = KnowledgeBase("./docs")            # indexes PDF, Markdown, TXT, HTML and source code
answer = kb.ask("How do I configure fallback routing?")
print(answer.text)
for source in answer.sources:
    print(f"- {source.path}:{source.start_line} (score {source.score:.2f})")

hits = kb.search("circuit breaker", top_k=3)
```

```bash
modelyard index ./docs
modelyard ask "How do I configure fallback routing?"
```

- Everything runs **offline**: local embeddings and a SQLite vector store.
- **Incremental re-indexing:** only changed files are embedded again.
- Token-based chunking with overlap, aware of code structure for source files.
- Respects `.gitignore` and `.modelyardignore`, and skips hidden files, binaries, oversized files and secret files (`.env`, `id_rsa`, `*.pem`, …).
- Retrieved text is clearly delimited and treated as **data, not instructions**. The remaining prompt-injection risk is documented in [SECURITY.md](SECURITY.md).

## 🖥️ Hardware & GPU installation

`llama-cpp-python` is compiled for your hardware during installation. Pick the right build:

| Platform | Install command |
|---|---|
| CPU only (any OS) | `pip install "modelyard[all]"` |
| Apple Silicon (Metal) | `CMAKE_ARGS="-DGGML_METAL=on" pip install "modelyard[all]"` |
| NVIDIA (CUDA) | `CMAKE_ARGS="-DGGML_CUDA=on" pip install "modelyard[all]"` |
| AMD (ROCm / HIP) | `CMAKE_ARGS="-DGGML_HIPBLAS=on" pip install "modelyard[all]"` |

To rebuild after switching backends, add `--force-reinstall --no-cache-dir llama-cpp-python`.

`modelyard doctor` shows your RAM, CPU cores, GPU type and VRAM. It also lists the quantization, GPU layers, context size and thread count Modelyard will pick for each model. Every value can be overridden in config (`local.n_gpu_layers`, `local.context_size`, `local.threads`).

## 🐳 Docker

```bash
docker compose -f docker/docker-compose.yml up -d
curl http://127.0.0.1:8000/health
```

The image uses a multi-stage build on a slim base, runs as a **non-root user**, works with a **read-only root filesystem**, has a `HEALTHCHECK` and contains no secrets. Models, keys and indexes live in a mounted volume. See [docs/deployment.md](docs/deployment.md) for TLS, reverse proxy and hardening.

## 🔐 Security

Modelyard is built to be exposed on networks, so the defaults are strict:

- **Loopback by default.** The server binds to `127.0.0.1`, and public binds require `--public` plus API-key auth.
- **Host-header allowlist on loopback.** Blocks DNS-rebinding attacks from malicious websites.
- **Hashed API keys.** Generated with `secrets`, stored only as Argon2id or scrypt hashes, and compared in constant time.
- **Secrets never in YAML.** The config only accepts `${ENV_VAR}` references or a `0600` secrets file. Secrets are wrapped in `SecretStr` and redacted from logs, errors, `config show`, metrics and cache keys.
- **Strict input validation.** Body size, message count and length, `max_tokens`, tools and embedding inputs are all limited, and unknown parameters are rejected with clear 4xx errors.
- **Rate limiting** per API key and per IP (token bucket). Queues and caches are bounded, and everything has a timeout.
- **SSRF protection.** Provider URLs must use https, and private, link-local and metadata IPs are blocked. This is checked when the config loads and again at connect time, which also defeats DNS rebinding. Redirects aren't followed, and TLS verification is always on.
- **Filesystem safety.** Paths are protected against traversal and symlink escapes, only `.gguf` files with GGUF magic bytes are loaded, and there's no pickle, `eval`, `exec` or `yaml.load`.
- **Special-token injection protection.** User content is tokenized without control tokens, so a message can't fake a `system` turn.
- **Tool calls are only returned**, never executed.
- **Request/response body logging is off** by default.

Read [SECURITY.md](SECURITY.md) for the threat model, the hardening guide and how to report a vulnerability privately.

## ⚙️ Configuration reference

Configuration is layered: **defaults → `modelyard.yaml` → `MODELYARD_*` environment variables → CLI flags / function arguments**. Nested keys use `__` in environment variables (for example `MODELYARD_SERVER__PORT=9000`). Run `modelyard config show` to print the effective config with secrets redacted. Every setting is documented in [`modelyard.example.yaml`](modelyard.example.yaml) and [`.env.example`](.env.example).

| Setting | Environment variable | Default | Description |
|---|---|---|---|
| `data_dir` | `MODELYARD_DATA_DIR` | `~/.local/share/modelyard` | Models, keys, cache, usage and indexes |
| `secrets_file` | `MODELYARD_SECRETS_FILE` | – | `NAME=value` file with `0600` permissions |
| `server.host` | `MODELYARD_SERVER__HOST` | `127.0.0.1` | Bind address |
| `server.port` | `MODELYARD_SERVER__PORT` | `8000` | Bind port |
| `server.allow_public_bind` | `MODELYARD_SERVER__ALLOW_PUBLIC_BIND` | `false` | Required for non-loopback hosts (`--public`) |
| `server.insecure_no_auth` | `MODELYARD_SERVER__INSECURE_NO_AUTH` | `false` | Allow a public bind without auth |
| `server.environment` | `MODELYARD_SERVER__ENVIRONMENT` | `production` | `development` enables `/docs` |
| `server.allowed_hosts` | `MODELYARD_SERVER__ALLOWED_HOSTS` | loopback names | Host-header allowlist |
| `server.trusted_proxies` | `MODELYARD_SERVER__TRUSTED_PROXIES` | `[]` | Proxies whose `X-Forwarded-For` is trusted |
| `server.cors.enabled` | `MODELYARD_SERVER__CORS__ENABLED` | `false` | Enable CORS with an explicit origin list |
| `auth.enabled` | `MODELYARD_AUTH__ENABLED` | `false` | Require `Authorization: Bearer mdy_...` |
| `limits.max_body_bytes` | `MODELYARD_LIMITS__MAX_BODY_BYTES` | `4194304` | Maximum request body size |
| `limits.max_tokens` | `MODELYARD_LIMITS__MAX_TOKENS` | `8192` | Ceiling for `max_tokens` |
| `limits.max_messages` | `MODELYARD_LIMITS__MAX_MESSAGES` | `256` | Messages per request |
| `rate_limit.per_key_per_minute` | `MODELYARD_RATE_LIMIT__PER_KEY_PER_MINUTE` | `600` | Requests per key per minute |
| `rate_limit.per_ip_per_minute` | `MODELYARD_RATE_LIMIT__PER_IP_PER_MINUTE` | `120` | Requests per IP per minute |
| `cache.backend` | `MODELYARD_CACHE__BACKEND` | `memory` | `memory`, `sqlite` or `none` |
| `cache.ttl_seconds` | `MODELYARD_CACHE__TTL_SECONDS` | `3600` | Cache entry lifetime |
| `local.max_loaded_models` | `MODELYARD_LOCAL__MAX_LOADED_MODELS` | `1` | Local models kept in memory (LRU) |
| `local.max_concurrency` | `MODELYARD_LOCAL__MAX_CONCURRENCY` | `1` | Parallel requests per local model |
| `local.max_queue_size` | `MODELYARD_LOCAL__MAX_QUEUE_SIZE` | `16` | Waiting requests per model before 503 |
| `local.n_gpu_layers` | `MODELYARD_LOCAL__N_GPU_LAYERS` | auto | GPU offload (`-1` = all) |
| `local.context_size` | `MODELYARD_LOCAL__CONTEXT_SIZE` | auto | Context window |
| `local.truncation` | `MODELYARD_LOCAL__TRUNCATION` | `error` | `error` or `drop_oldest` |
| `routing.strategy` | `MODELYARD_ROUTING__STRATEGY` | `fallback` | Default routing strategy |
| `retry.max_attempts` | `MODELYARD_RETRY__MAX_ATTEMPTS` | `3` | Attempts per provider |
| `circuit_breaker.cooldown_seconds` | `MODELYARD_CIRCUIT_BREAKER__COOLDOWN_SECONDS` | `30` | How long a failing provider is skipped |
| `network.allowed_networks` | `MODELYARD_NETWORK__ALLOWED_NETWORKS` | `[]` | Private networks providers may use |
| `rag.chunk_tokens` | `MODELYARD_RAG__CHUNK_TOKENS` | `400` | Chunk size in tokens |
| `rag.top_k` | `MODELYARD_RAG__TOP_K` | `5` | Retrieved chunks per question |
| `logging.level` | `MODELYARD_LOGGING__LEVEL` | `INFO` | Log level |
| `logging.log_bodies` | `MODELYARD_LOGGING__LOG_BODIES` | `false` | Log redacted request/response bodies |
| `metrics.require_auth` | `MODELYARD_METRICS__REQUIRE_AUTH` | `true` | Protect `/metrics` with API-key auth |

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Clients
        SDK["Python: Modelyard / AsyncModelyard"]
        OAI["OpenAI SDK, LangChain, curl, ..."]
        CLI["modelyard CLI"]
    end

    subgraph Server["FastAPI server"]
        MW["Middleware<br/>request id · body limits · auth · rate limit · logging"]
        RT["Routes<br/>/v1/chat · /v1/completions · /v1/embeddings · /v1/models"]
    end

    OAI --> MW --> RT
    SDK --> RUNTIME
    CLI --> RUNTIME
    RT --> RUNTIME

    RUNTIME["Runtime"] --> CACHE[("Response cache<br/>memory / SQLite")]
    RUNTIME --> USAGE[("Usage & cost")]
    RUNTIME --> ROUTER{"Router<br/>explicit · fallback<br/>cheapest · fastest"}

    ROUTER --> CB["Retry + circuit breaker"]
    CB --> LOCAL["Local provider"]
    CB --> CLOUD["Cloud providers<br/>OpenAI · Anthropic · Groq · OpenRouter · compatible"]

    LOCAL --> POOL["Model pool (LRU)<br/>+ per-model queue"]
    POOL --> ENGINE["llama.cpp engine<br/>(thread pool)"]
    LOCAL --> PROMPT["Templates · grammars · tools · context fitting"]
    POOL --> MANAGER["Model manager<br/>registry · downloader · SHA-256 · hardware"]

    CLOUD --> HTTP["Hardened HTTP client<br/>SSRF guard · no redirects · TLS"]

    KB["KnowledgeBase (RAG)"] --> RUNTIME
    KB --> STORE[("SQLite vector store")]
```

A request's journey through the server:

```mermaid
sequenceDiagram
    participant C as Client
    participant M as Middleware
    participant R as Runtime
    participant X as Router
    participant P as Provider
    C->>M: POST /v1/chat/completions
    M->>M: size limit · API key · rate limit
    M->>R: validated request
    R->>R: cache lookup
    R->>X: route(model)
    loop each target (strategy order)
        X->>P: call with retries (circuit breaker permitting)
        P-->>X: response or error
    end
    X-->>R: first successful response
    R->>R: record usage & cost, store in cache
    R-->>C: OpenAI-shaped JSON or SSE stream
```

More detail in [docs/architecture.md](docs/architecture.md).

## 🗺️ Roadmap

- [ ] First release on PyPI (v0.1.0)
- [ ] Vision input for local multimodal models
- [ ] OpenAI Responses API endpoint
- [ ] Rerankers for RAG
- [ ] Outbound HTTP proxy support
- [ ] Redis cache and rate-limit backend for multi-instance deployments
- [ ] OpenTelemetry tracing
- [ ] Speculative decoding for local models
- [ ] Web UI for chat and model management
- [ ] Windows GPU auto-detection improvements

## 🤝 Contributing

Contributions are very welcome! [CONTRIBUTING.md](CONTRIBUTING.md) covers development setup, tests, linting, type checking, security scans and how to add providers, loaders and cache backends.

**Good first issues:**

- Add a provider for another OpenAI-compatible service (Mistral, Together, Fireworks, DeepSeek).
- Add a document loader (`.docx`, `.epub`, `.ipynb`).
- Add a cache backend (Redis).
- Add more entries to the built-in model registry.
- Add a built-in chat template for another model family.
- Improve `modelyard doctor` output on Windows and Linux.

Please report security issues privately as described in [SECURITY.md](SECURITY.md), not in public issues.

## 📄 License

[MIT](LICENSE) © Modelyard contributors
