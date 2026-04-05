import asyncio
import html as html_module
import logging
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from app.config import settings
from app.models import SearchResultItem

logger = logging.getLogger(__name__)

# Matched both attribute orders in DuckDuckGo Lite HTML (href/class and class/href).
_DDGLITE_LINK_PATTERNS = (
    re.compile(
        r'<a[^>]+href="([^"]+)"[^>]*class=[\'"]result-link[\'"][^>]*>([^<]*)</a>',
        re.IGNORECASE,
    ),
    re.compile(
        r'<a[^>]*class=[\'"]result-link[\'"][^>]*href="([^"]+)"[^>]*>([^<]*)</a>',
        re.IGNORECASE,
    ),
)
# Fallback patterns for classic HTML UI when Lite returned empty or different markup.
_DDGHTML_LINK_PATTERNS = (
    re.compile(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>([^<]*)</a>',
        re.IGNORECASE,
    ),
    re.compile(
        r'<a[^>]+href="([^"]+)"[^>]+class="result__a"[^>]*>([^<]*)</a>',
        re.IGNORECASE,
    ),
)
_SNIPPET_LITE_RE = re.compile(
    r"<td[^>]*class=['\"]result-snippet['\"][^>]*>(.*?)</td>",
    re.IGNORECASE | re.DOTALL,
)
_SNIPPET_HTML_RE = re.compile(
    r'class="result__snippet"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)


def _uddg_href_to_url(href: str) -> str | None:
    # Unpacked DDG /l/?uddg=... into the destination URL to scrape.
    # Kept organic /l/ links only; skipped sponsored /y.js paths.
    h = href.strip()
    if h.startswith("//"):
        h = "https:" + h
    elif not h.startswith("http"):
        return None
    p = urlparse(h)
    host = p.netloc.lower().split(":")[0].rstrip(".")
    if not host.endswith("duckduckgo.com"):
        return None
    path = (p.path or "/").rstrip("/") or "/"
    if path != "/l":
        return None
    q = p.query.replace("&amp;", "&")
    if not q:
        return None
    params = parse_qs(q)
    uddg = (params.get("uddg") or [None])[0]
    if not uddg:
        return None
    dest = unquote(uddg)
    if not dest.startswith("http"):
        return None
    dest_host = urlparse(dest).netloc.lower().split(":")[0].rstrip(".")
    if dest_host.endswith("duckduckgo.com"):
        return None
    return dest


def _strip_tags(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    return html_module.unescape(re.sub(r"\s+", " ", s).strip())


def _parse_ddg_links(
    page: str,
    patterns: tuple[re.Pattern[str], ...],
    limit: int,
) -> list[SearchResultItem]:
    seen: set[str] = set()
    out: list[SearchResultItem] = []
    for pat in patterns:
        for m in pat.finditer(page):
            href, title = m.group(1), (m.group(2) or "").strip()
            real = _uddg_href_to_url(href)
            if not real or real in seen:
                continue
            seen.add(real)
            out.append(SearchResultItem(url=real, title=title or None, snippet=None))
            if len(out) >= limit:
                return out[:limit]
    return out[:limit]


def _merge_snippets(
    items: list[SearchResultItem],
    page: str,
    snippet_re: re.Pattern[str],
) -> list[SearchResultItem]:
    snippets = [_strip_tags(s) for s in snippet_re.findall(page)]
    merged: list[SearchResultItem] = []
    for i, it in enumerate(items):
        sn = snippets[i][:500] if i < len(snippets) and snippets[i] else None
        merged.append(
            SearchResultItem(url=it.url, title=it.title, snippet=sn),
        )
    return merged


async def _duckduckgo_lite_http(query: str, limit: int) -> list[SearchResultItem]:
    # Fetched Lite HTML without an API key; retried with POST if GET yielded nothing parseable.
    url = "https://lite.duckduckgo.com/lite/"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        timeout = httpx.Timeout(30.0)
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            trust_env=True,
        ) as client:
            r = await client.get(url, params={"q": query}, headers=headers)
            r.raise_for_status()
            page = r.text
            items = _parse_ddg_links(page, _DDGLITE_LINK_PATTERNS, limit)
            if not items:
                r2 = await client.post(
                    url,
                    data={"q": query},
                    headers={
                        **headers,
                        "Content-Type": "application/x-www-form-urlencoded",
                        "Referer": "https://lite.duckduckgo.com/",
                    },
                )
                r2.raise_for_status()
                page = r2.text
                items = _parse_ddg_links(page, _DDGLITE_LINK_PATTERNS, limit)
    except Exception as e:
        logger.warning("DuckDuckGo Lite HTTP failed: %s", e)
        return []

    if not items:
        logger.info(
            "DuckDuckGo Lite returned no parseable links (page len=%s, has result-link=%s)",
            len(page),
            "result-link" in page,
        )
        return []
    return _merge_snippets(items, page, _SNIPPET_LITE_RE)


async def _duckduckgo_html_http(query: str, limit: int) -> list[SearchResultItem]:
    # Hit html.duckduckgo.com when Lite came back empty or blocked.
    url = "https://html.duckduckgo.com/html/"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30.0),
            follow_redirects=True,
            trust_env=True,
        ) as client:
            r = await client.get(url, params={"q": query}, headers=headers)
            r.raise_for_status()
            page = r.text
    except Exception as e:
        logger.warning("DuckDuckGo HTML fallback failed: %s", e)
        return []

    items = _parse_ddg_links(page, _DDGHTML_LINK_PATTERNS, limit)
    if not items:
        logger.info(
            "DuckDuckGo HTML returned no links (page len=%s, has result__a=%s)",
            len(page),
            "result__a" in page,
        )
        return []
    return _merge_snippets(items, page, _SNIPPET_HTML_RE)


async def search_web(query: str, limit: int) -> list[SearchResultItem]:
    # Order: SerpAPI, Brave, then free DuckDuckGo fallbacks until hits appear.
    if settings.serpapi_key:
        return await _serpapi_search(query, limit)
    if settings.brave_api_key:
        return await _brave_search(query, limit)
    hits = await _duckduckgo_lite_http(query, limit)
    if hits:
        return hits
    hits = await _duckduckgo_html_http(query, limit)
    if hits:
        return hits
    legacy = await asyncio.to_thread(_duckduckgo_search, query, limit)
    if legacy:
        return legacy
    logger.warning(
        "All free search paths returned empty (Lite, HTML, duckduckgo_search). "
        "Check outbound HTTPS, proxies, or set BRAVE_API_KEY / SERPAPI_KEY."
    )
    return []


async def _brave_search(query: str, limit: int) -> list[SearchResultItem]:
    url = "https://api.search.brave.com/res/v1/web/search"
    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": settings.brave_api_key or "",
    }
    params = {"q": query, "count": min(limit, 20)}
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.get(url, headers=headers, params=params)
        r.raise_for_status()
        data = r.json()
    web = data.get("web") or {}
    results = web.get("results") or []
    out: list[SearchResultItem] = []
    for item in results[:limit]:
        u = item.get("url")
        if not u:
            continue
        out.append(
            SearchResultItem(
                url=u,
                title=item.get("title"),
                snippet=item.get("description"),
            )
        )
    return out


async def _serpapi_search(query: str, limit: int) -> list[SearchResultItem]:
    url = "https://serpapi.com/search.json"
    params: dict[str, Any] = {
        "q": query,
        "api_key": settings.serpapi_key,
        "num": min(limit, 20),
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
    organic = data.get("organic_results") or []
    out: list[SearchResultItem] = []
    for item in organic[:limit]:
        u = item.get("link")
        if not u:
            continue
        out.append(
            SearchResultItem(
                url=u,
                title=item.get("title"),
                snippet=item.get("snippet"),
            )
        )
    return out


def _duckduckgo_search(query: str, limit: int) -> list[SearchResultItem]:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        logger.warning("duckduckgo_search not installed")
        return []
    out: list[SearchResultItem] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=limit):
                u = r.get("href") or r.get("url")
                if not u:
                    continue
                out.append(
                    SearchResultItem(
                        url=u,
                        title=r.get("title"),
                        snippet=r.get("body"),
                    )
                )
    except Exception as e:
        logger.exception("DuckDuckGo search failed: %s", e)
    return out
