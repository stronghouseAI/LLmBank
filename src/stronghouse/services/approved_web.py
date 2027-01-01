"""Downloads for the book check: only exact, approved addresses, whatever else is asked.

Nobody approves each request here, so the limits are in the code: no other address, no
redirects, no data sent, and nothing at all in private mode. See docs/adr/0025-book-check.md.
"""

from __future__ import annotations

from collections.abc import Callable

import httpx

from stronghouse.core.privacy import OFFLINE_REASON
from stronghouse.core.text_extract import html_to_text

MAX_DOWNLOAD_BYTES = 3 * 1024 * 1024


class WebRefused(RuntimeError):
    """The address is not approved, or shai is offline on purpose. Nothing was sent."""


class SourceUnavailable(RuntimeError):
    """An approved page could not be downloaded."""


class ApprovedWeb:
    """Keeps each page for its own lifetime, so one check asks a site only once."""

    def __init__(
        self, addresses: frozenset[str], http: httpx.Client, is_offline: Callable[[], bool]
    ) -> None:
        self._addresses = addresses
        self._http = http
        self._is_offline = is_offline
        self._results: dict[str, str | SourceUnavailable] = {}

    @property
    def nothing_reached(self) -> bool:
        """True if pages were asked for and not one arrived: probably no internet."""
        results = self._results.values()
        return bool(results) and all(isinstance(r, SourceUnavailable) for r in results)

    def fetch(self, address: str) -> str:
        """The text of an approved page.

        Raises:
            WebRefused: if the address is not on the list, or private mode is on.
            SourceUnavailable: if the site did not give the page.
        """
        if address not in self._addresses:
            raise WebRefused(f"{address} is not an approved address.")
        if self._is_offline():
            raise WebRefused(OFFLINE_REASON)
        if address not in self._results:
            try:
                self._results[address] = self._download(address)
            except SourceUnavailable as error:
                self._results[address] = error
        result = self._results[address]
        if isinstance(result, SourceUnavailable):
            raise result
        return result

    def _download(self, address: str) -> str:
        host = httpx.URL(address).host
        try:
            with self._http.stream("GET", address, follow_redirects=False) as response:
                if response.status_code != httpx.codes.OK:
                    raise SourceUnavailable(f"{host} answered {response.status_code}")
                body = b""
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > MAX_DOWNLOAD_BYTES:
                        raise SourceUnavailable(f"{host} sent a page that is too large")
                is_html = "html" in response.headers.get("content-type", "").lower()
                text = body.decode(response.encoding or "utf-8", errors="replace")
        except httpx.HTTPError as error:
            raise SourceUnavailable(
                f"{host} could not be reached ({type(error).__name__})"
            ) from error
        return html_to_text(text) if is_html else text
