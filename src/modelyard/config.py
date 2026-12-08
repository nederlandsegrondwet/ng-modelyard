"""Layered configuration: defaults < modelyard.yaml < MODELYARD_* env vars < overrides."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field, IPvAnyNetwork, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from modelyard.exceptions import ConfigError, UnsafeURLError
from modelyard.schemas.common import ModelId, RequestLimits
from modelyard.schemas.errors import format_location
from modelyard.security.redaction import redact_mapping
from modelyard.security.secrets import SecretResolver, is_secret_reference, load_secrets_file
from modelyard.security.url_validation import UrlPolicy, is_loopback_host, validate_base_url

__all__ = [
    "AuthSettings",
    "CacheSettings",
    "CircuitBreakerSettings",
    "CorsSettings",
    "HubSettings",
    "LimitsSettings",
    "LocalSettings",
    "LoggingSettings",
    "MetricsSettings",
    "ModelPrice",
    "NetworkSettings",
    "ProviderSettings",
    "ProviderType",
    "RagSettings",
    "RateLimitSettings",
    "RetrySettings",
    "RouteRule",
    "RouteTarget",
    "RoutingSettings",
    "RoutingStrategy",
    "ServerSettings",
    "Settings",
    "UsageSettings",
    "default_data_dir",
    "load_settings",
]

ProviderType = Literal["openai", "anthropic", "groq", "openrouter", "openai_compatible"]
RoutingStrategy = Literal["explicit", "fallback", "cheapest", "fastest"]

LOCAL_PROVIDER: Final = "local"
MAX_CONFIG_BYTES: Final = 1024 * 1024
CONFIG_ENV_VAR: Final = "MODELYARD_CONFIG"
DEFAULT_CONFIG_FILE: Final = Path("modelyard.yaml")
DEFAULT_BASE_URLS: Final[Mapping[str, str]] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
DEFAULT_KEY_ENV: Final[Mapping[str, str]] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
_FORBIDDEN_HEADERS: Final = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "cookie",
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "anthropic-version",
    }
)
_HEADER_NAME: Final = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~\-]{1,64}$")
_PROVIDER_NAME: Final = re.compile(r"^[a-z][a-z0-9_\-]{0,31}$")
_ROUTE_PATTERN: Final = re.compile(r"^[A-Za-z0-9._:@+/*?\-]{1,256}$")
_INTERPOLATION: Final = re.compile(r"\$\$\{|\$\{([A-Za-z_][A-Za-z0-9_]{0,127})\}")

PositiveSeconds = Annotated[float, Field(gt=0, le=86_400)]


def default_data_dir() -> Path:
    """Return the platform data directory used when ``data_dir`` is not configured."""
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "modelyard"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "modelyard"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CorsSettings(_Section):
    """Cross-origin settings. Disabled by default; requires an explicit origin allowlist."""

    enabled: bool = False
    allow_origins: list[str] = Field(default_factory=list, max_length=64)
    allow_credentials: bool = False
    allow_methods: list[str] = Field(default_factory=lambda: ["GET", "POST"])
    allow_headers: list[str] = Field(
        default_factory=lambda: ["Authorization", "Content-Type", "X-Request-ID"]
    )
    max_age: int = Field(default=600, ge=0, le=86_400)

    @model_validator(mode="after")
    def _check_origins(self) -> Self:
        if not self.enabled:
            return self
        if not self.allow_origins:
            raise ValueError("cors.allow_origins must list explicit origins when CORS is enabled")
        for origin in self.allow_origins:
            if origin == "*" or "*" in origin:
                raise ValueError("cors.allow_origins must not contain wildcards")
            if not re.fullmatch(r"https?://[A-Za-z0-9.\-]+(:\d{1,5})?", origin):
                raise ValueError(f"cors origin '{origin}' must look like https://host[:port]")
        return self


class ServerSettings(_Section):
    """HTTP server settings."""

    host: str = Field(default="127.0.0.1", min_length=1, max_length=255)
    port: int = Field(default=8000, ge=1, le=65_535)
    allow_public_bind: bool = False
    insecure_no_auth: bool = False
    environment: Literal["production", "development"] = "production"
    enable_docs: bool = False
    allowed_hosts: list[str] = Field(default_factory=list, max_length=64)
    trusted_proxies: list[IPvAnyNetwork] = Field(default_factory=list, max_length=64)
    request_timeout: PositiveSeconds = 600.0
    graceful_shutdown_timeout: PositiveSeconds = 30.0
    cors: CorsSettings = Field(default_factory=CorsSettings)

    @property
    def is_loopback(self) -> bool:
        """Whether the server binds only to a loopback interface."""
        return is_loopback_host(self.host)

    @property
    def docs_enabled(self) -> bool:
        """Interactive docs are on in development or when explicitly enabled."""
        return self.enable_docs or self.environment == "development"

    @property
    def effective_allowed_hosts(self) -> list[str]:
        """Host header allowlist; defaults to loopback names when bound to loopback."""
        if self.allowed_hosts:
            return self.allowed_hosts
        if self.is_loopback:
            return ["localhost", "127.0.0.1", "[::1]", "::1"]
        return ["*"]


class AuthSettings(_Section):
    """API key authentication for the server."""

    enabled: bool = False
    key_store: Path | None = None
    verification_cache_ttl: float = Field(default=30.0, ge=0, le=300)


class LimitsSettings(_Section):
    """Request size and content limits."""

    max_body_bytes: int = Field(default=4 * 1024 * 1024, ge=1024, le=64 * 1024 * 1024)
    max_messages: int = Field(default=256, ge=1, le=10_000)
    max_message_chars: int = Field(default=200_000, ge=1, le=10_000_000)
    max_tokens: int = Field(default=8192, ge=1, le=1_000_000)
    max_tools: int = Field(default=64, ge=0, le=512)
    max_tool_schema_chars: int = Field(default=65_536, ge=256, le=1_000_000)
    max_n: int = Field(default=4, ge=1, le=16)
    max_embedding_inputs: int = Field(default=256, ge=1, le=4096)
    max_embedding_input_chars: int = Field(default=32_000, ge=1, le=1_000_000)
    max_prompts: int = Field(default=16, ge=1, le=256)

    def to_request_limits(self) -> RequestLimits:
        """Convert to the limits object used during request validation."""
        return RequestLimits(
            max_messages=self.max_messages,
            max_message_chars=self.max_message_chars,
            max_tokens=self.max_tokens,
            max_tools=self.max_tools,
            max_tool_schema_chars=self.max_tool_schema_chars,
            max_n=self.max_n,
            max_embedding_inputs=self.max_embedding_inputs,
            max_embedding_input_chars=self.max_embedding_input_chars,
            max_prompts=self.max_prompts,
            max_prompt_chars=self.max_message_chars,
        )


class RateLimitSettings(_Section):
    """Token-bucket rate limiting per API key and per client IP."""

    enabled: bool = True
    per_key_per_minute: int = Field(default=600, ge=1, le=1_000_000)
    per_ip_per_minute: int = Field(default=120, ge=1, le=1_000_000)
    burst: int = Field(default=30, ge=1, le=100_000)
    max_tracked_clients: int = Field(default=10_000, ge=100, le=1_000_000)


class CacheSettings(_Section):
    """Response cache."""

    backend: Literal["memory", "sqlite", "none"] = "memory"
    max_entries: int = Field(default=1024, ge=1, le=1_000_000)
    ttl_seconds: PositiveSeconds = 3600.0
    max_entry_bytes: int = Field(default=1024 * 1024, ge=1024, le=64 * 1024 * 1024)
    cache_nonzero_temperature: bool = False
    scope: Literal["key", "global"] = "key"
    sqlite_path: Path | None = None


class NetworkSettings(_Section):
    """Outbound network policy (SSRF protection)."""

    allowed_hosts: list[str] = Field(default_factory=list, max_length=256)
    allowed_networks: list[IPvAnyNetwork] = Field(default_factory=list, max_length=256)

    def to_policy(self) -> UrlPolicy:
        """Build the URL policy enforced on every outbound request."""
        return UrlPolicy(
            allowed_hosts=frozenset(
                host.strip("[]").rstrip(".").lower() for host in self.allowed_hosts
            ),
            allowed_networks=tuple(self.allowed_networks),
        )


class RetrySettings(_Section):
    """Retry policy with exponential backoff and full jitter."""

    max_attempts: int = Field(default=3, ge=1, le=10)
    base_delay: float = Field(default=0.25, ge=0, le=30)
    max_delay: float = Field(default=8.0, ge=0, le=120)


class CircuitBreakerSettings(_Section):
    """Circuit breaker that skips a failing provider for a cool-down period."""

    failure_threshold: int = Field(default=5, ge=1, le=1000)
    cooldown_seconds: PositiveSeconds = 30.0


class ModelPrice(_Section):
    """Price in USD per million tokens."""

    input_per_million: float = Field(default=0.0, ge=0)
    output_per_million: float = Field(default=0.0, ge=0)


class ProviderSettings(_Section):
    """A cloud or OpenAI-compatible provider."""

    type: ProviderType
    enabled: bool = True
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: SecretStr | None = None
    timeout: PositiveSeconds = 120.0
    connect_timeout: PositiveSeconds = 10.0
    models: list[ModelId] = Field(default_factory=list, max_length=1024)
    prices: dict[str, ModelPrice] = Field(default_factory=dict)
    extra_headers: dict[str, str] = Field(default_factory=dict, max_length=32)
    retry: RetrySettings | None = None
    circuit_breaker: CircuitBreakerSettings | None = None

    @model_validator(mode="after")
    def _check_headers(self) -> Self:
        for name, value in self.extra_headers.items():
            if not _HEADER_NAME.fullmatch(name) or name.lower() in _FORBIDDEN_HEADERS:
                raise ValueError(f"extra_headers: header '{name}' is not allowed")
            if any(character in value for character in "\r\n\x00") or len(value) > 4096:
                raise ValueError(f"extra_headers: value of '{name}' is invalid")
        if self.type == "openai_compatible" and not self.base_url:
            raise ValueError("base_url is required for openai_compatible providers")
        return self

    @property
    def effective_base_url(self) -> str:
        """The configured base URL or the provider type default."""
        return self.base_url or DEFAULT_BASE_URLS[self.type]


class LocalSettings(_Section):
    """Local llama.cpp inference."""

    enabled: bool = True
    models_dir: Path | None = None
    max_loaded_models: int = Field(default=1, ge=1, le=16)
    n_gpu_layers: int | None = Field(default=None, ge=-1, le=1000)
    context_size: int | None = Field(default=None, ge=256, le=1_048_576)
    threads: int | None = Field(default=None, ge=1, le=512)
    batch_size: int = Field(default=512, ge=1, le=8192)
    max_concurrency: int = Field(default=1, ge=1, le=64)
    max_queue_size: int = Field(default=16, ge=0, le=10_000)
    queue_timeout: PositiveSeconds = 60.0
    generation_timeout: PositiveSeconds = 300.0
    load_timeout: PositiveSeconds = 300.0
    chat_format: str | None = Field(default=None, pattern=r"^[a-z0-9_\-]{1,32}$")
    truncation: Literal["error", "drop_oldest"] = "error"
    embedding_model: ModelId | None = None


class HubSettings(_Section):
    """Hugging Face Hub access for model downloads."""

    endpoint: str = "https://huggingface.co"
    token: SecretStr | None = None
    registry_file: Path | None = None
    read_timeout: PositiveSeconds = 60.0
    disk_headroom_bytes: int = Field(default=1024**3, ge=0)


class RouteTarget(_Section):
    """One step in a route: a provider and the upstream model name."""

    provider: str = Field(min_length=1, max_length=32)
    model: ModelId | None = None


class RouteRule(_Section):
    """Routing rule for models matching ``match`` (glob)."""

    match: str = Field(pattern=_ROUTE_PATTERN.pattern)
    strategy: RoutingStrategy | None = None
    targets: list[RouteTarget] = Field(min_length=1, max_length=16)


class RoutingSettings(_Section):
    """Model routing."""

    strategy: RoutingStrategy = "fallback"
    default_model: ModelId | None = None
    routes: list[RouteRule] = Field(default_factory=list, max_length=1024)


class RagSettings(_Section):
    """Retrieval-augmented generation."""

    index_dir: Path | None = None
    embedding_model: ModelId = "nomic-embed-text-v1.5"
    chat_model: ModelId | None = None
    chunk_tokens: int = Field(default=400, ge=32, le=8192)
    chunk_overlap: int = Field(default=60, ge=0, le=4096)
    top_k: int = Field(default=5, ge=1, le=50)
    max_file_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=512 * 1024 * 1024)
    max_files: int = Field(default=20_000, ge=1, le=1_000_000)
    include_hidden: bool = False
    respect_gitignore: bool = True
    load_timeout: PositiveSeconds = 60.0

    @model_validator(mode="after")
    def _check_overlap(self) -> Self:
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("rag.chunk_overlap must be smaller than rag.chunk_tokens")
        return self


class LoggingSettings(_Section):
    """Structured logging."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["json", "console"] = "json"
    log_bodies: bool = False
    max_logged_body_chars: int = Field(default=2000, ge=0, le=100_000)


class MetricsSettings(_Section):
    """Prometheus metrics."""

    enabled: bool = True
    require_auth: bool = True


class UsageSettings(_Section):
    """Token usage and cost accounting."""

    enabled: bool = True
    db_path: Path | None = None


class Settings(BaseSettings):
    """The complete, validated Modelyard configuration. Build it with :func:`load_settings`."""

    model_config = SettingsConfigDict(
        env_prefix="MODELYARD_",
        env_nested_delimiter="__",
        extra="forbid",
        case_sensitive=False,
        validate_default=True,
    )

    data_dir: Path = Field(default_factory=default_data_dir)
    secrets_file: Path | None = None
    server: ServerSettings = Field(default_factory=ServerSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    limits: LimitsSettings = Field(default_factory=LimitsSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    network: NetworkSettings = Field(default_factory=NetworkSettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)
    circuit_breaker: CircuitBreakerSettings = Field(default_factory=CircuitBreakerSettings)
    providers: dict[str, ProviderSettings] = Field(default_factory=dict, max_length=64)
    local: LocalSettings = Field(default_factory=LocalSettings)
    hub: HubSettings = Field(default_factory=HubSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    rag: RagSettings = Field(default_factory=RagSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)
    usage: UsageSettings = Field(default_factory=UsageSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],  # noqa: ARG003
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,  # noqa: ARG003
        dotenv_settings: PydanticBaseSettingsSource,  # noqa: ARG003
        file_secret_settings: PydanticBaseSettingsSource,  # noqa: ARG003
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Only explicit arguments are read here; :func:`load_settings` performs layering."""
        return (init_settings,)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        self._check_bind()
        self._check_providers()
        self._check_routes()
        return self

    def _check_bind(self) -> None:
        if self.server.is_loopback:
            return
        if not self.server.allow_public_bind:
            raise ValueError(
                f"server.host '{self.server.host}' is not a loopback address; "
                "pass --public (server.allow_public_bind: true) to expose the server"
            )
        if not self.auth.enabled and not self.server.insecure_no_auth:
            raise ValueError(
                "binding to a non-loopback address requires auth.enabled: true "
                "(or --insecure-no-auth to explicitly run without authentication)"
            )

    def _check_providers(self) -> None:
        policy = self.network.to_policy()
        hub_endpoint = self.hub.endpoint
        try:
            validate_base_url(hub_endpoint, policy)
        except UnsafeURLError as error:
            raise ValueError(f"hub.endpoint: {error.message}") from error
        for name, provider in self.providers.items():
            if not _PROVIDER_NAME.fullmatch(name) or name == LOCAL_PROVIDER:
                raise ValueError(
                    f"provider name '{name}' must match [a-z][a-z0-9_-]* "
                    f"and must not be '{LOCAL_PROVIDER}'"
                )
            try:
                validate_base_url(provider.effective_base_url, policy)
            except UnsafeURLError as error:
                raise ValueError(f"providers.{name}.base_url: {error.message}") from error

    def _check_routes(self) -> None:
        known = set(self.providers)
        if self.local.enabled:
            known.add(LOCAL_PROVIDER)
        for index, rule in enumerate(self.routing.routes):
            for target in rule.targets:
                if target.provider not in known:
                    raise ValueError(
                        f"routing.routes[{index}]: unknown or disabled provider '{target.provider}'"
                    )

    @property
    def models_dir(self) -> Path:
        """Directory holding downloaded GGUF models."""
        return self.local.models_dir or self.data_dir / "models"

    @property
    def key_store_path(self) -> Path:
        """SQLite file with hashed server API keys."""
        return self.auth.key_store or self.data_dir / "keys.db"

    @property
    def usage_db_path(self) -> Path:
        """SQLite file with usage and cost records."""
        return self.usage.db_path or self.data_dir / "usage.db"

    @property
    def cache_db_path(self) -> Path:
        """SQLite file for the persistent response cache."""
        return self.cache.sqlite_path or self.data_dir / "cache.db"

    @property
    def rag_index_dir(self) -> Path:
        """Directory holding knowledge base indexes."""
        return self.rag.index_dir or self.data_dir / "indexes"

    def redacted_dump(self) -> dict[str, Any]:
        """Return the effective configuration with every secret masked."""
        dumped: dict[str, Any] = redact_mapping(self.model_dump(mode="json"))
        return dumped


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        size = path.stat().st_size
        if size > MAX_CONFIG_BYTES:
            raise ConfigError(f"Config file '{path}' exceeds {MAX_CONFIG_BYTES} bytes.")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"Config file '{path}' does not exist.") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Config file '{path}' is not valid YAML: {error}") from error
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(f"Config file '{path}' could not be read.") from error
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file '{path}' must contain a mapping at the top level.")
    return data


def _reject_plaintext_secrets(data: Mapping[str, Any]) -> None:
    candidates: list[tuple[str, Any]] = []
    providers = data.get("providers")
    if isinstance(providers, Mapping):
        candidates += [
            (f"providers.{name}.api_key", entry.get("api_key"))
            for name, entry in providers.items()
            if isinstance(entry, Mapping)
        ]
    hub = data.get("hub")
    if isinstance(hub, Mapping):
        candidates.append(("hub.token", hub.get("token")))
    for field, value in candidates:
        if value is not None and not (isinstance(value, str) and is_secret_reference(value)):
            raise ConfigError(
                f"Plaintext secrets are not allowed in the config file (found in {field}). "
                "Use a ${ENV_VAR} reference instead."
            )


def _interpolate(value: Any, resolver: SecretResolver, location: str) -> Any:
    if isinstance(value, dict):
        return {
            key: _interpolate(item, resolver, f"{location}.{key}") for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _interpolate(item, resolver, f"{location}[{index}]") for index, item in enumerate(value)
        ]
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match[str]) -> str:
        if match.group(0) == "$${":
            return "${"
        secret = resolver.lookup(match.group(1))
        if secret is None:
            raise ConfigError(
                f"Variable '{match.group(1)}' referenced in {location.lstrip('.')} is not set."
            )
        return secret.get_secret_value()

    return _INTERPOLATION.sub(substitute, value)


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def _apply_default_keys(data: dict[str, Any], resolver: SecretResolver) -> None:
    providers = data.get("providers")
    if isinstance(providers, dict):
        for entry in providers.values():
            if isinstance(entry, dict) and entry.get("api_key") is None:
                env_name = DEFAULT_KEY_ENV.get(str(entry.get("type")))
                secret = resolver.lookup(env_name) if env_name else None
                if secret is not None:
                    entry["api_key"] = secret
    hub = data.setdefault("hub", {})
    if isinstance(hub, dict) and hub.get("token") is None:
        token = resolver.lookup("HF_TOKEN")
        if token is not None:
            hub["token"] = token


def _locate_config(config_file: Path | None) -> Path | None:
    if config_file is not None:
        return config_file.expanduser()
    from_env = os.environ.get(CONFIG_ENV_VAR)
    if from_env:
        return Path(from_env).expanduser()
    return DEFAULT_CONFIG_FILE if DEFAULT_CONFIG_FILE.is_file() else None


def _secrets_path(*layers: Mapping[str, Any]) -> Path | None:
    for layer in reversed(layers):
        value = layer.get("secrets_file")
        if value:
            return Path(str(value)).expanduser()
    return None


def _format_validation_error(error: pydantic.ValidationError) -> str:
    lines = [
        f"  - {format_location(item['loc']) or '(root)'}: "
        f"{item['msg'].removeprefix('Value error, ')}"
        for item in error.errors(include_input=False, include_url=False)
    ]
    return "Invalid configuration:\n" + "\n".join(lines)


def load_settings(
    config_file: Path | None = None, overrides: Mapping[str, Any] | None = None
) -> Settings:
    """Load and validate configuration from all layers.

    Precedence (lowest to highest): defaults, YAML file, ``MODELYARD_*`` environment variables,
    ``overrides`` (CLI flags or function arguments).

    Raises:
        ConfigError: With a readable list of every problem found.
    """
    overrides = dict(overrides or {})
    path = _locate_config(config_file)
    raw_yaml = _read_yaml(path) if path is not None else {}
    _reject_plaintext_secrets(raw_yaml)
    env_data: dict[str, Any] = EnvSettingsSource(Settings)()
    secrets_path = _secrets_path(raw_yaml, env_data, overrides)
    file_secrets = load_secrets_file(secrets_path) if secrets_path else {}
    resolver = SecretResolver(os.environ, file_secrets)
    yaml_data = _interpolate(raw_yaml, resolver, "")
    merged = _deep_merge(_deep_merge(yaml_data, env_data), overrides)
    _apply_default_keys(merged, resolver)
    try:
        return Settings.model_validate(merged)
    except pydantic.ValidationError as error:
        raise ConfigError(_format_validation_error(error)) from None
