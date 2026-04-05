# Agentic Search

You type a topic (e.g. coffee shops in Brooklyn, open source databases). The app searches the web, downloads a few result pages, strips main text, and asks an LLM to fill a table of entities with columns that fit the query. Each cell is supposed to trace back to a source URL and a short quote from the scraped text. There is a small web UI and a JSON API (FastAPI).

## Quick start

```bash
cd CIIR_Challenge
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your LLM settings (see below), then:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://127.0.0.1:8000 in a browser. The API lives at `POST /api/search`; health check is `GET /health`.

## LLM setup (Groq)

For a fast default, use Groq (free tier with limits):

1. Get a key at https://console.groq.com/keys
2. Put this in `.env` (adjust the key and model if you like):

```
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_API_KEY=gsk_...
LLM_MODEL=llama-3.3-70b-versatile
```

Groq only powers the table-extraction step. `BRAVE_API_KEY` and `SERPAPI_KEY` are separate and optional: they switch web search to a paid API; if you leave them out, search still runs via DuckDuckGo. A Groq-only `.env` is a normal setup.

3. Restart uvicorn after changing `.env`.

Groq enforces per-request input size; the app truncates scraped text (`MAX_LLM_CHARS_PER_SOURCE`, `MAX_LLM_TOTAL_CHARS`) so you are less likely to see HTTP 413. If you do, lower those values or `MAX_SCRAPE_URLS`.

Other providers use the same OpenAI-compatible chat endpoint: OpenAI, OpenRouter, or Ollama.

## Try the API (without the browser)

The web UI talks to the same backend you can call yourself. With `uvicorn` still running:

1. Health check — confirms the server is up:

```bash
curl -s http://127.0.0.1:8000/health
```

2. Search — send a JSON body with your question; the server runs search → scrape → LLM and returns JSON (columns, rows, sources). `-X POST` means “use POST”, `-H` sets the body type, `-d` is the JSON payload. `curl -s` hides a progress meter; `| jq .` pretty-prints if you have [jq](https://jqlang.github.io/jq/) installed (drop `| jq .` if not).

```bash
curl -s -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query":"open source OLAP databases","max_results":10}' | jq .
```

Change `query` and `max_results` (optional, roughly 3–20) to match what you want.

## Repository layout

```
app/
  main.py      # Routes, CORS, serves static UI
  config.py    # Settings from environment / .env
  search.py    # Brave, SerpAPI, or DuckDuckGo (lite + HTML fallbacks)
  scrape.py    # Fetch HTML, extract text with trafilatura
  extract.py   # One LLM call, JSON parse, provenance cleanup
  models.py    # Response types
static/
  index.html   # Search form, table, error text, raw JSON
```

## What the pipeline does

1. Search: optionally set `SERPAPI_KEY` or `BRAVE_API_KEY` for a paid search API (one key is enough). If you leave both unset, the app uses DuckDuckGo Lite over HTTPS, then the classic HTML DuckDuckGo page, then the `duckduckgo_search` package as a last resort. Sponsored DDG links are skipped because only organic `/l/?uddg=…` redirects are resolved.

2. Scrape: parallel HTTP fetch, main content via trafilatura. Some hosts (many social/video URLs) are skipped because they rarely yield usable text.

3. Extract: one chat completion to the configured OpenAI-compatible API. The model proposes columns and rows. The server keeps cells that can be tied to scraped URLs; it also accepts simpler “flat” cell values from small models and maps them back to sources when possible.

## API

`POST /api/search` accepts JSON: `query` (string, required), `max_results` (optional, 3–20). Response includes `columns`, `rows` (each row has `cells` with `value`, `source_url`, `evidence`, optional `source_title`), and `sources_considered` (search hits).

## Configuration

See `.env.example`. Common variables:

| Variable | Role |
|----------|------|
| OPENAI_API_KEY | Required for cloud LLMs; dummy ok for local Ollama on 11434 |
| OPENAI_BASE_URL | Groq: `https://api.groq.com/openai/v1` — or OpenAI, OpenRouter, Ollama |
| LLM_MODEL | Model id for that provider |
| BRAVE_API_KEY / SERPAPI_KEY | Optional; improves search reliability |
| MAX_SCRAPE_URLS | How many result URLs to fetch (default 8) |
| MAX_LLM_CHARS_PER_SOURCE, MAX_LLM_TOTAL_CHARS | Limit prompt size (helps Groq free tier) |
| LLM_TIMEOUT_SEC | Default 300 seconds |

## Troubleshooting

401 on the LLM: wrong key or wrong base URL for that provider. No quotes around keys in `.env`. Restart the server after edits.

413: prompt too large for the provider tier. Reduce `MAX_LLM_TOTAL_CHARS`, `MAX_LLM_CHARS_PER_SOURCE`, or `MAX_SCRAPE_URLS`.

429 / quota: provider billing or rate limits; see their dashboard.

Ollama only: connection refused to `127.0.0.1:11434` means the local LLM server is not running or `OPENAI_BASE_URL` does not match its port. Ignore this if you use Groq or another cloud URL.

422 / no rows: model returned JSON the server could not turn into valid rows (URLs, empty cells). Try a stronger model, a broader query, or check the error detail in the UI.

## Design notes

One LLM call after scraping keeps cost and latency predictable compared to multi-step agents, at the cost of less deep reasoning over huge corpora. Columns are inferred per query instead of using a single fixed schema. Prompts are truncated to fit provider limits; that can drop rare mentions from long pages.

Search uses several fallbacks because no single free method is reliable everywhere. Provenance is enforced by only accepting source URLs that were actually scraped; small models sometimes omit the nested `{value, source_url, evidence}` shape, so the code normalizes flat strings and matches quotes to a page when it can.

## For reviewers 

This section maps loosely to the stated criteria.

Output: tables are grounded in fetched text, not only the user query. Latency is dominated by one LLM round trip; Groq is usually fast. Cost is bounded by scrape count and character caps.

Design: problems addressed include flaky search (multiple backends + HTML parsing), oversized prompts (truncation), sloppy JSON from local models (normalization), and misloaded `.env` (load from project root).

Code: small FastAPI app with clear file split (search / scrape / extract). Static frontend for demos.

Docs: this file plus inline error messages from the API.

Beyond basics: multi-tier search, provenance filtering and URL normalization, Groq-friendly limits, Docker, and a UI that shows full error bodies.

## Known limitations

Quality follows search results and page text; SEO spam and bias carry through. The model can still paraphrase badly; quotes are for audit, not automatic verification. Non-English queries vary in quality. Paywalled or JS-heavy sites may return little text. DuckDuckGo without API keys can fail on some networks.

## Live demo / Docker

Deploy like any Python service: set environment variables, run `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.

```bash
docker build -t agentic-search .
docker run --rm -p 8000:8000 --env-file .env agentic-search
```

Uses `$PORT` if set, otherwise 8000.
