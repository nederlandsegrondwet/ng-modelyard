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
        return self.status_code


class ConfigError(ModelyardError):
    default_code = "config_error"


class OptionalDependencyError(ModelyardError):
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
    status_code = 400
    error_type = "invalid_request_error"


class RequestTooLargeError(ValidationError):
    status_code = 413
    default_code = "request_too_large"


class ContextLengthExceededError(ValidationError):
    default_code = "context_length_exceeded"


class UnsupportedFeatureError(ValidationError):
    default_code = "unsupported_feature"


class PathSecurityError(ValidationError):
    default_code = "invalid_path"


class AuthenticationError(ModelyardError):
    status_code = 401
    error_type = "invalid_request_error"
    default_code = "invalid_api_key"


class PermissionDeniedError(ModelyardError):
    status_code = 403
    error_type = "invalid_request_error"
    default_code = "permission_denied"


class NotFoundError(ModelyardError):
    status_code = 404
    error_type = "invalid_request_error"
    default_code = "not_found"


class ModelNotFoundError(NotFoundError):
    default_code = "model_not_found"

    def __init__(self, model: str):
        super().__init__(f"The model '{model}' does not exist or is not available.", param="model")
        self.model = model


class RateLimitError(ModelyardError):
    status_code = 429
    error_type = "rate_limit_error"
    default_code = "rate_limit_exceeded"

    def __init__(self, message: str, *, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after


class QueueFullError(ModelyardError):
    status_code = 503
    default_code = "queue_full"

    def __init__(self, model: str, *, retry_after: float = 1.0):
        super().__init__(f"The request queue for model '{model}' is full. Retry later.")
        self.retry_after = retry_after


class ModelLoadError(ModelyardError):
    default_code = "model_load_failed"


class GenerationTimeoutError(ModelyardError):
    status_code = 504
    default_code = "generation_timeout"


class ProviderError(ModelyardError):
    status_code = 502
    error_type = "upstream_error"
    default_code = "provider_error"

    def __init__(self, message: str, *, provider: str, upstream_status: int | None = None):
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.upstream_status = upstream_status

    @property
    def retryable(self) -> bool:
        status = self.upstream_status
        return status is None or status in (408, 409, 425, 429) or status >= 500


class ProviderTimeoutError(ProviderError):
    status_code = 504
    default_code = "provider_timeout"


class CircuitOpenError(ProviderError):
    status_code = 503
    default_code = "provider_unavailable"

    def __init__(self, provider: str, *, retry_after: float):
        super().__init__("temporarily disabled after repeated failures", provider=provider)
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return False


class UnsafeURLError(ProviderError):
    default_code = "blocked_upstream_address"

    @property
    def retryable(self) -> bool:
        return False


class AllProvidersFailedError(ModelyardError):
    status_code = 502
    error_type = "upstream_error"
    default_code = "all_providers_failed"

    def __init__(self, model: str, errors: Sequence[ModelyardError]):
        summary = "; ".join(error.message for error in errors) or "no providers available"
        super().__init__(f"All providers failed for model '{model}': {summary}")
        self.errors = tuple(errors)

    @property
    def http_status(self) -> int:
        statuses = {error.http_status for error in self.errors}
        return statuses.pop() if len(statuses) == 1 else self.status_code


class DownloadError(ModelyardError):
    default_code = "download_failed"


class IntegrityError(DownloadError):
    default_code = "integrity_check_failed"


class InsufficientDiskSpaceError(DownloadError):
    status_code = 507
    default_code = "insufficient_storage"


class KnowledgeBaseError(ModelyardError):
    default_code = "knowledge_base_error"
