import json
import logging
import re
from typing import Any
from urllib.parse import urlparse

import httpx

from app.config import ENV_FILE_PATH, settings
from app.models import AgenticSearchResponse, CellProvenance, EntityRow, SearchResultItem

logger = logging.getLogger(__name__)


# Raised when the model returned JSON but no rows survived validation (URLs, evidence, etc.).
class EmptyExtractionError(RuntimeError):
    pass


SYSTEM_PROMPT = (
    "You are a research assistant. You receive labeled excerpts from web pages (each block starts with SOURCE_URL: ...).\n"
    "Your job:\n"
    "1. Infer what kind of entities the user cares about from their topic query.\n"
    "2. Choose 4–8 table columns that best describe those entities for this query (short snake_case ids, e.g. name, location, focus_area).\n"
    "3. Extract distinct real-world entities (companies, places, products, tools, etc.) that appear in the excerpts.\n"
    "4. For EVERY cell, you MUST tie the value to evidence: copy a short verbatim quote from the excerpts that supports that cell. The quote must come from the same SOURCE_URL you cite.\n"
    "5. If you cannot support a cell with a quote from the provided text, leave value as empty string and explain in row-level optional field only if needed — prefer omitting uncertain entities.\n"
    "6. Do not invent URLs. source_url must exactly match one of the SOURCE_URL lines provided.\n"
    "7. Return ONLY valid JSON matching the schema described in the user message. No markdown fences."
)


def _cap_bundles_for_llm(
    query: str,
    bundles: list[tuple[str, str | None, str]],
) -> list[tuple[str, str | None, str]]:
    # Trimmed each page; dropped trailing sources until the prompt fit Groq-style limits.
    if not bundles:
        return bundles

    def shrink(per: int, src: list[tuple[str, str | None, str]]) -> list[tuple[str, str | None, str]]:
        out: list[tuple[str, str | None, str]] = []
        suffix = "\n[...truncated for LLM size limit...]"
        for url, title, text in src:
            t = (text or "").strip()
            if len(t) > per:
                t = t[:per] + suffix
            out.append((url, title, t))
        return out

    working = list(bundles)
    per = max(500, settings.max_llm_chars_per_source)
    max_total = max(8000, settings.max_llm_total_chars)
    capped = shrink(per, working)
    user_len = len(_build_user_payload(query, capped))

    while user_len > max_total and per > 800:
        per = int(per * 0.82)
        capped = shrink(per, working)
        user_len = len(_build_user_payload(query, capped))

    while user_len > max_total and len(working) > 1:
        working = working[:-1]
        capped = shrink(per, working)
        user_len = len(_build_user_payload(query, capped))

    while user_len > max_total and per > 400:
        per = max(400, int(per * 0.75))
        capped = shrink(per, working)
        user_len = len(_build_user_payload(query, capped))

    if user_len > max_total:
        logger.warning(
            "LLM prompt still large (%s chars) after truncation; consider lowering MAX_SCRAPE_URLS",
            user_len,
        )

    return capped


def _build_user_payload(
    query: str,
    bundles: list[tuple[str, str | None, str]],
) -> str:
    # Concatenated the topic, each SOURCE_URL block, and the JSON schema reminder for the model.
    parts = [
        f'TOPIC_QUERY: {query}\n',
        "Below are page extracts. Each section is one source.\n",
    ]
    for url, title, text in bundles:
        head = f"SOURCE_URL: {url}\n"
        if title:
            head += f"PAGE_TITLE: {title}\n"
        parts.append(head + "BODY:\n" + text + "\n---\n")
    parts.append(
        "\nRespond with JSON of this exact shape:\n"
        "{\n"
        '  "columns": ["col_id_1", "col_id_2", ...],\n'
        '  "rows": [\n'
        "    {\n"
        '      "cells": {\n'
        '        "col_id_1": {"value": "...", "source_url": "<exact SOURCE_URL>", '
        '"evidence": "<verbatim snippet from that source>", "source_title": "optional page title"},\n'
        "        ...\n"
        "      }\n"
        "    }\n"
        "  ],\n"
        '  "notes": "optional brief note about coverage or gaps"\n'
        "}\n"
        "Rules:\n"
        '- columns[0] should usually be "name" or equivalent identifier for the entity type.\n'
        "- 5–25 rows if the sources contain that many distinct entities; fewer is fine if sources are thin.\n"
        "- evidence must be copied from the BODY of the matching SOURCE_URL (substring match allowed).\n"
    )
    return "".join(parts)


def _llm_401_message() -> str:
    key = settings.openai_api_key or ""
    base = settings.openai_base_url.lower()
    bits: list[str] = [
        "LLM API returned 401 Unauthorized (wrong key for this API, or key revoked).",
        f"Look for OPENAI_API_KEY in {ENV_FILE_PATH} (no quotes; restart uvicorn after edits).",
        f"Current OPENAI_BASE_URL is {settings.openai_base_url}.",
    ]
    if not key:
        bits.append("The loaded API key is empty — check the variable name and that the file is saved.")
    else:
        bits.append(f"Loaded key length is {len(key)} characters.")
    if key.startswith("sk-or-v1") and "openrouter.ai" not in base:
        bits.append(
            "Key looks like OpenRouter — set OPENAI_BASE_URL=https://openrouter.ai/api/v1 "
            "and LLM_MODEL=openai/gpt-4o-mini (get a key at https://openrouter.ai/keys)."
        )
    if key.startswith("sk-proj") and "openrouter.ai" in base:
        bits.append(
            "Key looks like OpenAI (sk-proj-…) but the URL is OpenRouter — use an OpenRouter key, "
            "or set OPENAI_BASE_URL=https://api.openai.com/v1 for OpenAI."
        )
    bits.append("OpenAI keys: https://platform.openai.com/api-keys")
    return " ".join(bits)


def _llm_error_body(r: httpx.Response) -> str:
    try:
        j = r.json()
        err = j.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
    except Exception:
        pass
    return (r.text or "")[:800]


def _extract_json_object(raw: str) -> dict[str, Any]:
    # Stripped optional ```json fences, then parsed the first {...} slice.
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object in model output")
    return json.loads(raw[start : end + 1])


def _url_key(u: str) -> str:
    # Built a fuzzy match key; small models often omitted https:// or added extra slashes.
    u = (u or "").strip()
    if not u:
        return ""
    if not u.startswith(("http://", "https://")):
        u = "https://" + u.lstrip("/")
    try:
        p = urlparse(u)
        host = (p.netloc or "").lower().lstrip("www.")
        path = (p.path or "/").rstrip("/") or ""
        return f"{host}{path}"
    except Exception:
        return u.lower()


def _resolve_canonical_source_url(src: str, allowed_urls: set[str]) -> str | None:
    # Mapped model output to one of the scraped SOURCE_URL lines.
    s = (src or "").strip()
    if not s:
        return None
    if s in allowed_urls:
        return s
    sk = _url_key(s)
    for u in allowed_urls:
        if _url_key(u) == sk:
            return u
    if len(sk) >= 15:
        for u in allowed_urls:
            uk = _url_key(u)
            if sk in uk or uk in sk:
                return u
    return None


def _cell_to_provenance(
    cell_raw: Any,
    allowed_urls: set[str],
    bundles: list[tuple[str, str | None, str]],
) -> CellProvenance | None:
    # Handled both a full cell dict and a bare string (Ollama often returned the latter).
    if cell_raw is None:
        return None

    val = ""
    src = ""
    ev = ""
    st: str | None = None

    if isinstance(cell_raw, dict):
        val = str(cell_raw.get("value") or "").strip()
        src = str(cell_raw.get("source_url") or "").strip()
        ev = str(cell_raw.get("evidence") or "").strip()
        t = cell_raw.get("source_title")
        st = str(t).strip() if t else None
    elif isinstance(cell_raw, (str, int, float, bool)):
        val = str(cell_raw).strip()
    else:
        return None

    if not val and not ev:
        return None

    canonical = _resolve_canonical_source_url(src, allowed_urls)
    if not canonical and ev:
        canonical = _fallback_url_from_evidence(ev, bundles)
    if not canonical and val:
        canonical = _fallback_url_from_evidence(val, bundles)
    if not canonical and val:
        vl = val.lower()
        for url, _title, text in bundles:
            if vl and vl in (text or "").lower():
                canonical = url
                break
    if not canonical and bundles:
        canonical = bundles[0][0]

    if not canonical:
        return None

    return CellProvenance(
        value=val,
        source_url=canonical,
        evidence=ev or val[:200],
        source_title=st,
    )


def _fallback_url_from_evidence(
    evidence: str,
    bundles: list[tuple[str, str | None, str]],
) -> str | None:
    # Reattached the quote to the correct source when the model cited the wrong URL but the text matched elsewhere.
    ev = (evidence or "").strip()
    if len(ev) < 12:
        return None
    needle = ev[:400]
    for url, _title, text in bundles:
        body = (text or "").replace("\n", " ")
        if needle in text or ev[:120] in text:
            return url
    return None


def _looks_like_ollama() -> bool:
    b = (settings.openai_base_url or "").lower()
    return "11434" in b or "ollama" in b


async def run_extraction(
    query: str,
    scraped: list[tuple[str, str, str | None]],
    search_meta: list[SearchResultItem],
) -> AgenticSearchResponse:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set (required for extraction).")

    # Packed (url, title, text) to match scrape_urls row order.
    bundles = [(url, title, text) for url, text, title in scraped]
    bundles = _cap_bundles_for_llm(query, bundles)
    user_content = _build_user_payload(query, bundles)
    logger.info("LLM user message length: %s chars (~%s tokens est.)", len(user_content), len(user_content) // 4)

    url = f"{settings.openai_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in settings.openai_base_url.lower():
        headers["HTTP-Referer"] = settings.openrouter_http_referer or "http://127.0.0.1:8000"
        headers["X-Title"] = settings.openrouter_x_title
    body: dict[str, Any] = {
        "model": settings.llm_model,
        "temperature": 0.1 if _looks_like_ollama() else 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
            r = await client.post(url, headers=headers, json=body)
            if r.status_code >= 400:
                logger.error("LLM error %s: %s", r.status_code, r.text[:2000])
            if r.status_code == 401:
                raise RuntimeError(_llm_401_message())
            if r.status_code == 403:
                raise RuntimeError(
                    "LLM API returned 403 Forbidden — account may lack access to this model or billing is disabled."
                )
            if r.status_code == 429:
                raise RuntimeError(
                    "LLM API returned 429 — rate limit or quota exceeded. For OpenAI: add a payment method and "
                    "buy credits at https://platform.openai.com/account/billing , check usage limits, or wait and retry. "
                    "You can also switch to OpenRouter (set OPENAI_BASE_URL=https://openrouter.ai/api/v1 and use "
                    "their key + model id). Details: https://platform.openai.com/docs/guides/error-codes/api-errors"
                )
            if r.status_code == 413:
                raise RuntimeError(
                    "LLM API returned 413 — request too large. Lower MAX_LLM_CHARS_PER_SOURCE and "
                    "MAX_LLM_TOTAL_CHARS in .env (defaults are set for Groq free tier). You can also set "
                    "MAX_SCRAPE_URLS=4 to fetch fewer pages."
                )
            if r.status_code == 404 and _looks_like_ollama():
                detail = _llm_error_body(r)
                raise RuntimeError(
                    f"Ollama has no model named {settings.llm_model!r} locally (404). Run: "
                    f"`ollama pull {settings.llm_model}` then `ollama list` — LLM_MODEL must match a listed name. "
                    f"Try `ollama pull llama3.2` if tags like :3b fail. API said: {detail}"
                )
            if r.status_code >= 400:
                detail = _llm_error_body(r)
                raise RuntimeError(f"LLM API error {r.status_code}: {detail}")
            try:
                data = r.json()
            except json.JSONDecodeError:
                raise RuntimeError(
                    f"LLM returned a non-JSON body (status {r.status_code}). First 800 chars: {r.text[:800]!r}"
                ) from None
    except httpx.ConnectError as e:
        raise RuntimeError(
            f"Cannot connect to the LLM at {settings.openai_base_url}. "
            "If you use Ollama: start the Ollama app or run `ollama serve`, check that the model exists "
            f"(`ollama list`), and that OPENAI_BASE_URL and LLM_MODEL in .env match. Underlying error: {e}"
        ) from e
    except httpx.TimeoutException as e:
        raise RuntimeError(
            f"LLM request timed out after {settings.llm_timeout_sec}s. Set LLM_TIMEOUT_SEC=600 (or higher) "
            "in .env for slow local models / large prompts, then restart the server."
        ) from e

    choices = data.get("choices")
    if not choices:
        raise RuntimeError(
            f"LLM JSON has no 'choices' (wrong URL or API shape?). Keys: {list(data.keys())!r} snippet: {str(data)[:700]!r}"
        )
    msg = (choices[0] or {}).get("message") or {}
    content = msg.get("content")
    if content is None:
        raise RuntimeError(
            f"LLM response missing message.content. First choice: {choices[0]!r}"
        )
    try:
        parsed = _extract_json_object(content)
    except (json.JSONDecodeError, ValueError) as e:
        raise RuntimeError(
            f"Model output was not valid JSON ({e}). First 400 chars: {(content or '')[:400]!r}"
        ) from e

    columns: list[str] = list(parsed.get("columns") or [])
    raw_rows = parsed.get("rows") or []
    notes = parsed.get("notes")

    # Kept only cells tied to a scraped URL; dropped the rest.
    allowed_urls = {u for u, _, _ in bundles}
    rows: list[EntityRow] = []
    for rr in raw_rows:
        cells_raw = (rr or {}).get("cells") or {}
        cells: dict[str, CellProvenance] = {}
        for col in columns:
            c = cells_raw.get(col)
            prov = _cell_to_provenance(c, allowed_urls, bundles)
            if prov:
                cells[col] = prov
        if cells:
            rows.append(EntityRow(cells=cells))

    if not rows:
        preview = (content or "")[:600].replace("\n", " ")
        logger.warning(
            "Extraction produced 0 rows: columns=%s raw_rows=%s preview=%r",
            columns,
            len(raw_rows),
            preview,
        )
        raise EmptyExtractionError(
            "The model returned no usable rows. Common with local models: wrong or truncated `source_url` "
            f"(must match one of the SOURCE_URL lines), or invalid JSON. Parsed columns={columns!r}, "
            f"raw row count={len(raw_rows)}. Try a broader query, `ollama pull llama3.1:8b` and "
            f"LLM_MODEL=llama3.1:8b, or increase MAX_LLM_TOTAL_CHARS. Output preview: {preview!r}"
        )

    return AgenticSearchResponse(
        query=query,
        columns=columns,
        rows=rows,
        sources_considered=search_meta,
        notes=str(notes) if notes else None,
    )
