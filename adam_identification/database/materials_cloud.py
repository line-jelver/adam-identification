"""Shared HTTP transport for the Materials Cloud structure clients.

:class:`MaterialsCloudClient` owns the ``httpx`` client, the bounded LRU cache
helper and the JSON ``GET`` used against every Materials Cloud host (OPTIMADE,
the MCXD metadata API and the AiiDA REST API): transient-error retry, redirect
refusal, a response-size cap and status-code mapping. It knows nothing about a
database's wire format; each database client subclasses it and adds its own
search, hydration and mapping.

Cross-references:
    - ``adam_identification.database.mc3d`` — ``MC3DClient``, a subclass.
    - ``adam_identification.database.mc2d`` — ``MC2DClient``, a subclass.
    - ``adam_identification.exceptions`` — ``DatabaseAPIError``, ``DatabaseHTTPError``,
      ``MaterialNotFoundError``.
    - ``adam_identification.database.retry`` — status-code-based transient retry policy.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Any, ClassVar, Self

import httpx

from adam_identification.database.retry import retry_on_transient_error
from adam_identification.exceptions import (
    DatabaseAPIError,
    DatabaseHTTPError,
    MaterialNotFoundError,
)

try:
    _ADAM_VERSION = _pkg_version("adam-identification")
except PackageNotFoundError:  # pragma: no cover - editable/dev install edge case
    _ADAM_VERSION = "0.0.0"

#: Decoded-body cap for a single response. The bounded endpoints the clients
#: call never legitimately return anything close to this size; it exists only
#: as a defensive ceiling against an anomalously large response.
_MAX_RESPONSE_BYTES = 5 * 1024 * 1024


class MaterialsCloudClient:
    """HTTP transport and cache helper shared by the Materials Cloud clients.

    Subclasses set :attr:`provider_name`, which labels error messages and
    retry logs.

    Args:
        client: Optional pre-built ``httpx.Client`` (e.g. for tests with a
            mocked transport). If omitted, this instance creates and owns
            one, with redirects disabled unconditionally — the JSON
            endpoints have no legitimate reason to redirect at all.
        timeout_s: Total read/write/pool timeout in seconds. The connect
            timeout is fixed at 5 seconds regardless of this value.
        max_core_cache_entries: Bounded LRU size for each cache a subclass
            fills through :meth:`_cache_put`. The caches are per-instance and
            do not persist beyond this object's lifetime.

    Raises:
        ValueError: If ``max_core_cache_entries`` is below 1.
    """

    provider_name: ClassVar[str]

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        timeout_s: float = 20.0,
        max_core_cache_entries: int = 100,
    ) -> None:
        if max_core_cache_entries < 1:
            raise ValueError("max_core_cache_entries must be >= 1")
        self._max_cache_entries = max_core_cache_entries

        if client is not None:
            self._client = client
        else:
            timeout = httpx.Timeout(connect=5.0, read=timeout_s, write=timeout_s, pool=timeout_s)
            user_agent = (
                f"ADaM/{_ADAM_VERSION} {type(self).__name__} (+https://github.com/line-jelver/ADaM)"
            )
            self._client = httpx.Client(
                timeout=timeout,
                follow_redirects=False,
                headers={"Accept": "application/json", "User-Agent": user_agent},
            )
        self._owns_client = client is None

        self.transient_retries = 0
        """Transient retries consumed since client construction."""

    def close(self) -> None:
        """Close the underlying HTTP client if this instance created it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ── Bounded LRU cache helper ─────────────────────────────────────────────

    def _cache_put(self, cache: OrderedDict[str, Any], key: str, value: Any) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self._max_cache_entries:
            cache.popitem(last=False)

    # ── HTTP transport (retry + status mapping + bounded streaming) ────────

    def get_json(
        self,
        url: str,
        *,
        operation: str,
        params: dict[str, str] | None = None,
        not_found_message: str | None = None,
        max_response_bytes: int | None = None,
    ) -> Any:
        """GET ``url`` and return the decoded JSON body.

        Applies the client's transient-error retry, redirect refusal and
        response-size cap, so every Materials Cloud host is read the same way.

        Args:
            url: Absolute URL.
            operation: Short label used in error messages and retry logs.
            params: Query parameters.
            not_found_message: When set, an HTTP 404 raises
                :class:`MaterialNotFoundError` with this message.
            max_response_bytes: Response-size cap for this request. Defaults
                to the 5 MB cap; pass a larger one for an endpoint that
                returns a whole database, such as the MCXD ``/overview``.

        Raises:
            MaterialNotFoundError: On a 404 when ``not_found_message`` is set.
            DatabaseHTTPError: On any other non-2xx status.
            DatabaseAPIError: On a network error, an oversized or redirected
                response, or a non-JSON body.
        """

        def _once() -> Any:
            return self._get_json_once(
                url,
                params=params,
                operation=operation,
                not_found_message=not_found_message,
                max_response_bytes=max_response_bytes,
            )

        outcome = retry_on_transient_error(_once, label=f"{self.provider_name}:{operation}")
        self.transient_retries += outcome.transient_retries
        return outcome.value

    def _get_json_once(
        self,
        url: str,
        *,
        operation: str,
        params: dict[str, str] | None,
        not_found_message: str | None,
        max_response_bytes: int | None,
    ) -> Any:
        provider = self.provider_name
        try:
            body, status_code = self._stream_bounded(url, params, max_response_bytes)
        except httpx.RequestError as error:
            raise DatabaseAPIError(
                f"{provider} network error during {operation} for {url}: {error}"
            ) from error

        if status_code == 404 and not_found_message is not None:
            raise MaterialNotFoundError(not_found_message)

        if status_code >= 400:
            snippet = body.decode("utf-8", errors="replace")[:500]
            raise DatabaseHTTPError(
                f"{provider} {operation} returned HTTP {status_code} for {url}: {snippet}",
                provider=provider,
                operation=operation,
                status_code=status_code,
            )

        try:
            return json.loads(body)
        except json.JSONDecodeError as error:
            raise DatabaseAPIError(
                f"{provider} {operation} returned a non-JSON body (HTTP {status_code}) for {url}."
            ) from error

    def _stream_bounded(
        self,
        url: str,
        params: dict[str, str] | None,
        max_response_bytes: int | None = None,
    ) -> tuple[bytes, int]:
        """GET *url*, rejecting redirects and enforcing the response-size cap.

        The cap is ``max_response_bytes``, or ``_MAX_RESPONSE_BYTES`` when
        that is ``None``. Streams the response body so an oversized payload
        is aborted mid-download rather than fully buffered first.
        """
        limit = _MAX_RESPONSE_BYTES if max_response_bytes is None else max_response_bytes
        with self._client.stream("GET", url, params=params) as response:
            if response.is_redirect:
                location = response.headers.get("location", "<unknown>")
                raise DatabaseAPIError(
                    f"{self.provider_name} response redirected to {location!r}; refusing to follow."
                )
            chunks = bytearray()
            for chunk in response.iter_bytes():
                chunks.extend(chunk)
                if len(chunks) > limit:
                    raise DatabaseAPIError(
                        f"{self.provider_name} response for {url} exceeded the {limit}-byte cap."
                    )
            return bytes(chunks), response.status_code


__all__ = ["MaterialsCloudClient"]
