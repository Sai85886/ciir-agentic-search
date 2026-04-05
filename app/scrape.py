import logging
from urllib.parse import urlparse

import httpx
import trafilatura

from app.config import settings

logger = logging.getLogger(__name__)

# Skipped: rarely got usable article text from these hosts.
BLOCKED_HOST_SUFFIXES = (
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "instagram.com",
    "twitter.com",
    "x.com",
)


def _should_skip_url(url: str) -> bool:
    try:
        host = urlparse(url).netloc.lower()
        if host.startswith("www."):
            host = host[4:]
    except Exception:
        return True
    for s in BLOCKED_HOST_SUFFIXES:
        if s in host or host.endswith(s):
            return True
    return False


async def fetch_page_text(client: httpx.AsyncClient, url: str) -> tuple[str, str | None]:
    # Fetched HTML, extracted main text with trafilatura, truncated huge pages.
    if _should_skip_url(url):
        return "", None
    try:
        r = await client.get(
            url,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (compatible; CIIR-AgenticBot/1.0; +https://github.com/) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        if r.status_code >= 400:
            return "", None
        raw = r.text
        if len(raw) > 2_000_000:
            raw = raw[:2_000_000]
        extracted = trafilatura.extract(
            raw,
            url=url,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        title = trafilatura.metadata.extract_metadata(raw)
        page_title = title.title if title and title.title else None
        text = (extracted or "").strip()
        if len(text) > settings.max_chars_per_page:
            text = text[: settings.max_chars_per_page] + "\n[...truncated...]"
        return text, page_title
    except Exception as e:
        logger.debug("fetch failed %s: %s", url, e)
        return "", None


async def scrape_urls(urls: list[str]) -> list[tuple[str, str, str | None]]:
    # Parallel fetch; kept (url, main text, HTML title when present).
    timeout = httpx.Timeout(settings.scrape_timeout_sec)
    limits = httpx.Limits(max_connections=10, max_keepalive_connections=5)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        import asyncio

        tasks = [fetch_page_text(client, u) for u in urls]
        texts = await asyncio.gather(*tasks)
    out: list[tuple[str, str, str | None]] = []
    for u, (text, title) in zip(urls, texts, strict=True):
        if text and len(text) > 200:
            out.append((u, text, title))
    return out
