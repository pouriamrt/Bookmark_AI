"""Fetch the readable text of bookmarked pages."""

import asyncio
import logging
from html.parser import HTMLParser
from ipaddress import IPv4Address, IPv6Network, ip_address

import httpx

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 2000
MAX_BYTES = 1_000_000
MAX_REDIRECTS = 5
TOTAL_TIMEOUT = 15
# Some sites reject the default python-httpx agent.
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; bookmark-indexer)",
    "Accept-Encoding": "identity",
}
_NAT64 = IPv6Network("64:ff9b::/96")
_SKIPPED_TAGS = {"script", "style", "noscript", "template", "svg", "nav", "footer"}


class _TextExtractor(HTMLParser):
    """Collect the title, summary and visible text of an HTML page."""

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.summary = ""
        self._body: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIPPED_TAGS:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "meta" and not self.summary:
            values = dict(attrs)
            if (values.get("name") or values.get("property")) in {
                "description",
                "og:description",
            }:
                self.summary = values.get("content") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title += data
        else:
            self._body.append(data)

    def text(self) -> str:
        parts = (self.title, self.summary, " ".join(self._body))
        # Without angle brackets a page cannot close the prompt's <page_text> tag.
        no_tags = str.maketrans("<>", "  ")
        lines = (" ".join(part.translate(no_tags).split()) for part in parts)
        return "\n".join(line for line in lines if line)[:MAX_TEXT_CHARS]


async def _resolve(host: str) -> list[str]:
    """Return every IP address *host* resolves to."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    return [info[4][0] for info in infos]


def _is_public(address: str) -> bool:
    ip = ip_address(address.split("%")[0])
    # NAT64 addresses carry an IPv4 target in their last 32 bits.
    if ip in _NAT64:
        ip = IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip.is_global


async def _require_public_host(request: httpx.Request) -> None:
    """Block local and private addresses; runs before every request."""
    # shortcut: a hostile site could change its DNS between this check and the
    # connection; connect to the checked IP if this ever runs on a shared server.
    # raw_host is the encoded name httpx connects to; url.host can differ from it.
    addresses = await _resolve(request.url.raw_host.decode("ascii"))
    if not all(_is_public(address) for address in addresses):
        raise httpx.RequestError("not a public address", request=request)


def page_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    """Create the HTTP client that ``fetch_page_text`` expects."""
    return httpx.AsyncClient(
        headers=_HEADERS,
        timeout=10,
        event_hooks={"request": [_require_public_host]},
        transport=transport,
        # A proxy would resolve names itself and bypass the address check.
        trust_env=False,
    )


async def _read_html(client: httpx.AsyncClient, url: str) -> str:
    """Download at most ``MAX_BYTES`` of an HTML page, or return ``""``."""
    request = client.build_request("GET", url)
    # Redirects are followed here because httpx reads their bodies without a limit.
    for _ in range(MAX_REDIRECTS + 1):
        response = await client.send(request, stream=True)
        try:
            if response.next_request:
                request = response.next_request
                continue
            response.raise_for_status()
            headers = response.headers
            if "html" not in headers.get("content-type", ""):
                return ""
            # Decompressing could expand a tiny response to gigabytes.
            if headers.get("content-encoding", "identity") != "identity":
                return ""
            body = bytearray()
            async for chunk in response.aiter_raw():
                body += chunk
                if len(body) >= MAX_BYTES:
                    break
            encoding = response.encoding or "utf-8"
            return bytes(body[:MAX_BYTES]).decode(encoding, errors="replace")
        finally:
            await response.aclose()
    return ""


async def fetch_page_text(client: httpx.AsyncClient, url: str) -> str:
    """Return the page's title, summary and text, or ``""`` if unavailable."""
    if not url.lower().startswith(("http://", "https://")):
        return ""
    try:
        async with asyncio.timeout(TOTAL_TIMEOUT):
            html = await _read_html(client, url)
        extractor = _TextExtractor()
        extractor.feed(html)
        return extractor.text()
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, LookupError) as error:
        logger.debug("No page text for %s: %r", url, error)
        return ""
