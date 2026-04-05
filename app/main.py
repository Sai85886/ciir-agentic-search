import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.extract import EmptyExtractionError, run_extraction
from app.models import AgenticSearchResponse
from app.scrape import scrape_urls
from app.search import search_web

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(title="Agentic Search", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    max_results: int | None = Field(default=None, ge=3, le=20)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/search", response_model=AgenticSearchResponse)
async def agentic_search(body: SearchRequest) -> AgenticSearchResponse:
    # Pipeline: web search, scrape top hits, one LLM call to build the table.
    q = body.query.strip()
    limit = body.max_results or settings.max_search_results

    try:
        hits = await search_web(q, limit)
    except Exception as e:
        logger.exception("search failed")
        raise HTTPException(status_code=502, detail=f"Search failed: {e!s}") from e

    if not hits:
        raise HTTPException(
            status_code=503,
            detail=(
                "No search results: DuckDuckGo (lite + HTML) and the library fallback all returned nothing. "
                "Confirm outbound HTTPS works, try again, or set BRAVE_API_KEY or SERPAPI_KEY in .env."
            ),
        )

    urls = [h.url for h in hits[: settings.max_scrape_urls]]
    scraped = await scrape_urls(urls)
    if not scraped:
        raise HTTPException(
            status_code=502,
            detail="Could not extract text from search results (pages blocked or empty).",
        )

    if not settings.openai_api_key:
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is not configured on the server.",
        )

    try:
        result = await run_extraction(q, scraped, hits)
    except EmptyExtractionError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.exception("extraction failed")
        raise HTTPException(status_code=502, detail=str(e)) from e

    if not result.rows:
        raise HTTPException(
            status_code=422,
            detail="Model returned no entities; try a broader query or different sources.",
        )
    return result


@app.get("/")
async def root():
    index = STATIC_DIR / "index.html"
    if index.is_file():
        return FileResponse(index)
    return {"message": "POST /api/search with JSON {query, max_results?}"}


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
