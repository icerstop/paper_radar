"""Shared resilient HTTP machinery for JSON scholarly providers."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from paper_radar.domain.errors import (
    SourceParseError,
    SourceRateLimited,
    SourceRequestError,
    SourceUnavailable,
)

logger = logging.getLogger(__name__)

TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
MAX_ERROR_RESPONSE_CHARS = 4_096

Sleep = Callable[[float], Awaitable[None]]
MonotonicClock = Callable[[], float]
type QueryParams = Mapping[str, str | int | float | bool]


class RequestPacer:
    """Serialize request starts and enforce a process-local minimum interval."""

    def __init__(
        self,
        minimum_interval_seconds: float,
        *,
        sleep: Sleep = asyncio.sleep,
        monotonic: MonotonicClock = time.monotonic,
    ) -> None:
        if minimum_interval_seconds < 0:
            raise ValueError("minimum request interval cannot be negative")
        self._minimum_interval = minimum_interval_seconds
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_started_at: float | None = None
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        """Wait until one request may start."""

        async with self._lock:
            now = self._monotonic()
            if self._last_started_at is not None:
                remaining = self._minimum_interval - (now - self._last_started_at)
                if remaining > 0:
                    await self._sleep(remaining)
            self._last_started_at = self._monotonic()


def retry_after_seconds(response: httpx.Response) -> float | None:
    """Parse an HTTP ``Retry-After`` header as a non-negative delay."""

    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        delay = float(raw)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None or retry_at.utcoffset() is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        delay = (retry_at.astimezone(UTC) - datetime.now(UTC)).total_seconds()
    return max(0.0, delay)


class ResilientHttpClient:
    """JSON-provider HTTP client with pacing and bounded retry semantics."""

    def __init__(
        self,
        *,
        source: str,
        base_url: str,
        timeout_seconds: float,
        max_retries: int,
        max_retry_after_seconds: float,
        request_delay_seconds: float = 0.0,
        user_agent: str = "PaperRadar/0.1",
        default_headers: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
        pacer: RequestPacer | None = None,
    ) -> None:
        if not source.strip():
            raise ValueError("source name cannot be blank")
        if timeout_seconds <= 0:
            raise ValueError("HTTP timeout must be positive")
        if max_retries < 0:
            raise ValueError("maximum retries cannot be negative")
        if max_retry_after_seconds <= 0:
            raise ValueError("maximum Retry-After must be positive")

        self.source = source
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._max_retry_after = max_retry_after_seconds
        self._headers = {"User-Agent": user_agent, **dict(default_headers or {})}
        self._client = client
        self._owns_client = client is None
        self._sleep = sleep
        self._pacer = pacer or RequestPacer(request_delay_seconds, sleep=sleep)
        self.retry_count = 0

    async def __aenter__(self) -> ResilientHttpClient:
        await self._get_client()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close a client created by this adapter; injected clients remain owned by callers."""

        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout),
                headers=self._headers,
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
            )
        return self._client

    @staticmethod
    def _backoff_seconds(attempt: int) -> float:
        return min(float(2**attempt), 30.0)

    def _url(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path
        return f"{self._base_url}/{path.lstrip('/')}"

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        json: object | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Issue one request, mapping terminal provider failures to domain errors."""

        client = await self._get_client()
        request_headers = {**self._headers, **dict(headers or {})}
        for attempt in range(self._max_retries + 1):
            await self._pacer.wait()
            try:
                response = await client.request(
                    method,
                    self._url(path),
                    params=params,
                    json=json,
                    headers=request_headers,
                    timeout=self._timeout,
                )
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise SourceUnavailable(
                        f"{self.source} request failed after {attempt + 1} attempts",
                        source=self.source,
                    ) from exc
                self.retry_count += 1
                await self._sleep(self._backoff_seconds(attempt))
                continue

            if response.is_success:
                return response

            is_transient = response.status_code in TRANSIENT_STATUSES or response.status_code >= 500
            retry_after = retry_after_seconds(response)
            if is_transient and retry_after is not None and retry_after > self._max_retry_after:
                message = (
                    f"{self.source} requested a {retry_after:g}s retry delay, exceeding "
                    f"the configured {self._max_retry_after:g}s ceiling"
                )
                if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
                    raise SourceRateLimited(
                        message,
                        source=self.source,
                        retry_after=retry_after,
                        status_code=response.status_code,
                    )
                raise SourceUnavailable(
                    message,
                    source=self.source,
                    status_code=response.status_code,
                )

            if is_transient and attempt < self._max_retries:
                self.retry_count += 1
                delay = max(self._backoff_seconds(attempt), retry_after or 0.0)
                logger.warning(
                    "Retrying transient provider response",
                    extra={
                        "source": self.source,
                        "retry_number": attempt + 1,
                        "status_code": response.status_code,
                    },
                )
                await self._sleep(delay)
                continue

            if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
                raise SourceRateLimited(
                    f"{self.source} rate limit persisted after {attempt + 1} attempts",
                    source=self.source,
                    retry_after=retry_after,
                    status_code=response.status_code,
                )
            if is_transient:
                raise SourceUnavailable(
                    f"{self.source} returned HTTP {response.status_code} after "
                    f"{attempt + 1} attempts",
                    source=self.source,
                    status_code=response.status_code,
                )
            raise SourceRequestError(
                f"{self.source} rejected the request with HTTP {response.status_code}",
                source=self.source,
                status_code=response.status_code,
                response_body=response.text[:MAX_ERROR_RESPONSE_CHARS],
            )

        raise AssertionError("bounded provider retry loop exhausted unexpectedly")

    async def request_json(
        self,
        method: str,
        path: str,
        *,
        params: QueryParams | None = None,
        json: object | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> object:
        """Issue a request and decode its JSON response."""

        response = await self.request(
            method,
            path,
            params=params,
            json=json,
            headers=headers,
        )
        try:
            return response.json()
        except ValueError as exc:
            raise SourceParseError(
                f"{self.source} returned malformed JSON", source=self.source
            ) from exc


__all__ = ["RequestPacer", "ResilientHttpClient", "retry_after_seconds"]
