"""Exception hierarchy for Modelyard; every error maps to an HTTP status and OpenAI error type."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from modelyard.security.redaction import redact_text

__all__ = [
    "AllProvidersFailedError",
    "AuthenticationError",
    "CircuitOpenError",
    "ConfigError",
    "ContextLengthExceededError",
    "DownloadError",
    "GenerationTimeoutError",
    "InsufficientDiskSpaceError",
    "IntegrityError",
    "KnowledgeBaseError",
    "ModelLoadError",
    "ModelNotFoundError",
    "ModelyardError",
    "NotFoundError",
    "OptionalDependencyError",
    "PathSecurityError",
    "PermissionDeniedError",
    "ProviderError",
    "ProviderTimeoutError",
    "QueueFullError",
    "RateLimitError",
    "RequestTooLargeError",
    "UnsafeURLError",
    "UnsupportedFeatureError",
    "ValidationError",
]


class ModelyardError(Exception):
    """Base class for all Modelyard errors. Messages are redacted on construction."""

    status_code: ClassVar[int] = 500
    error_type: ClassVar[str] = "server_error"
    default_code: ClassVar[str | None] = None

    def __init__(self, message: str, *, param: str | None = None, code: str | None = None):
        self.message = redact_text(message)
        self.param = param
        self.code = code if code is not None else self.default_code
        super().__init__(self.message)

    @property
    def http_status(self) -> int:
        """HTTP status code that represents this error."""
        return self.status_code


class ConfigError(ModelyardError):
    """The configuration is invalid or incomplete."""

    default_code = "config_error"


class OptionalDependencyError(ModelyardError):
    """A feature needs an optional extra that is not installed."""

    status_code = 501
    default_code = "missing_dependency"

    def __init__(self, package: str, extra: str):
        super().__init__(
            f"This feature requires the '{package}' package. "
            f'Install it with: pip install "modelyard[{extra}]"'
        )
        self.package = package
        self.extra = extra


class ValidationError(ModelyardError):
    """A request or argument is invalid."""

    status_code = 400
    error_type = "invalid_request_error"


class RequestTooLargeError(ValidationError):
    """The request body or one of its parts exceeds a configured limit."""

    status_code = 413
    default_code = "request_too_large"


class ContextLengthExceededError(ValidationError):
    """The prompt does not fit in the model context window."""

    default_code = "context_length_exceeded"


class UnsupportedFeatureError(ValidationError):
    """The selected model or provider does not support a requested feature."""

    default_code = "unsupported_feature"


class PathSecurityError(ValidationError):
    """A path or model name is unsafe (traversal, absolute path, symlink escape)."""

    default_code = "invalid_path"


class AuthenticationError(ModelyardError):
    """Missing or invalid API key."""

    status_code = 401
    error_type = "invalid_request_error"
    default_code = "invalid_api_key"


class PermissionDeniedError(ModelyardError):
    """The caller is authenticated but not allowed to perform the action."""

    status_code = 403
    error_type = "invalid_request_error"
    default_code = "permission_denied"


class NotFoundError(ModelyardError):
    """A requested resource does not exist."""

    status_code = 404
    error_type = "invalid_request_error"
    default_code = "not_found"


class ModelNotFoundError(NotFoundError):
    """The requested model is unknown, not downloaded or not routable."""

    default_code = "model_not_found"

    def __init__(self, model: str):
        super().__init__(f"The model '{model}' does not exist or is not available.", param="model")
        self.model = model


class RateLimitError(ModelyardError):
    """The caller exceeded its request rate."""

    status_code = 429
    error_type = "rate_limit_error"
    default_code = "rate_limit_exceeded"

    def __init__(self, message: str, *, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after


class QueueFullError(ModelyardError):
    """The per-model request queue is full."""

    status_code = 503
    default_code = "queue_full"

    def __init__(self, model: str, *, retry_after: float = 1.0):
        super().__init__(f"The request queue for model '{model}' is full. Retry later.")
        self.retry_after = retry_after


class ModelLoadError(ModelyardError):
    """A local model could not be loaded."""

    default_code = "model_load_failed"


class GenerationTimeoutError(ModelyardError):
    """Local generation exceeded its time budget."""

    status_code = 504
    default_code = "generation_timeout"


class ProviderError(ModelyardError):
    """An upstream provider returned an error or an invalid response."""

    status_code = 502
    error_type = "upstream_error"
    default_code = "provider_error"

    def __init__(self, message: str, *, provider: str, upstream_status: int | None = None):
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.upstream_status = upstream_status

    @property
    def retryable(self) -> bool:
        """Whether retrying the same provider could succeed."""
        status = self.upstream_status
        return status is None or status in (408, 409, 425, 429) or status >= 500


class ProviderTimeoutError(ProviderError):
    """An upstream provider did not answer in time."""

    status_code = 504
    default_code = "provider_timeout"


class CircuitOpenError(ProviderError):
    """The provider is temporarily skipped by its circuit breaker."""

    status_code = 503
    default_code = "provider_unavailable"

    def __init__(self, provider: str, *, retry_after: float):
        super().__init__("temporarily disabled after repeated failures", provider=provider)
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        """An open circuit is never retried immediately."""
        return False


class UnsafeURLError(ProviderError):
    """An outbound request targeted a blocked address (SSRF protection)."""

    default_code = "blocked_upstream_address"

    @property
    def retryable(self) -> bool:
        """A blocked address never becomes allowed by retrying."""
        return False


class AllProvidersFailedError(ModelyardError):
    """Every provider in a fallback chain failed."""

    status_code = 502
    error_type = "upstream_error"
    default_code = "all_providers_failed"

    def __init__(self, model: str, errors: Sequence[ModelyardError]):
        summary = "; ".join(error.message for error in errors) or "no providers available"
        super().__init__(f"All providers failed for model '{model}': {summary}")
        self.errors = tuple(errors)

    @property
    def http_status(self) -> int:
        """Use the shared status of all causes when they agree, otherwise 502."""
        statuses = {error.http_status for error in self.errors}
        return statuses.pop() if len(statuses) == 1 else self.status_code


class DownloadError(ModelyardError):
    """A model download failed."""

    default_code = "download_failed"


class IntegrityError(DownloadError):
    """A downloaded file does not match its published checksum."""

    default_code = "integrity_check_failed"


class InsufficientDiskSpaceError(DownloadError):
    """There is not enough free disk space for a download."""

    status_code = 507
    default_code = "insufficient_storage"


class KnowledgeBaseError(ModelyardError):
    """A knowledge base operation failed."""

    default_code = "knowledge_base_error"
