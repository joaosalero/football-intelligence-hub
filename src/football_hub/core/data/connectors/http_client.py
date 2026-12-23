"""Safe HTTPS fetcher with strict host allowlist and bounded payload reads."""

from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from football_hub.core.security.validators import SecurityValidationError


ALLOWED_DATA_HOSTS: frozenset[str] = frozenset(
    {
        "www.football-data.co.uk",
        "football-data.co.uk",
        "api.football-data.org",
        "raw.githubusercontent.com",
    }
)
DEFAULT_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB
USER_AGENT = "FootballIntelligenceHub/0.1 (local-first)"

UrlOpener = Callable[..., Any]


def validate_data_source_url(url: str) -> str:
    """Validate that a remote data URL uses HTTPS and an allowlisted public host."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme != "https":
        raise SecurityValidationError("Conectores externos devem usar HTTPS exclusivamente.")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_DATA_HOSTS:
        raise SecurityValidationError(
            f"Host externo não autorizado para ingestão de dados: {host or 'vazio'}."
        )
    return cleaned


class _ValidatedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates every HTTP redirect target against the strict HTTPS allowlist."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_data_source_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _safe_urlopen(request: urllib.request.Request, timeout: float = 30.0) -> Any:
    opener = urllib.request.build_opener(_ValidatedRedirectHandler)
    return opener.open(request, timeout=timeout)


class SafeDataFetcher:
    """Downloads bounded public football datasets safely using stdlib urllib."""

    def __init__(
        self,
        *,
        opener: UrlOpener | None = None,
        timeout_seconds: float = 30.0,
        max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    ) -> None:
        self._opener = opener or _safe_urlopen
        self._timeout = timeout_seconds
        self._max_bytes = max_bytes

    def fetch_bytes(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        """Fetch raw bytes from an allowlisted HTTPS endpoint with size bounds."""
        validated_url = validate_data_source_url(url)
        req_headers = {"User-Agent": USER_AGENT}
        if headers:
            req_headers.update(headers)

        request = urllib.request.Request(validated_url, headers=req_headers, method="GET")
        with self._opener(request, timeout=self._timeout) as response:
            data = response.read(self._max_bytes + 1)
            if len(data) > self._max_bytes:
                raise SecurityValidationError(
                    f"Download excedeu o limite seguro de {self._max_bytes} bytes."
                )
            return bytes(data)
