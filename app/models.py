from pydantic import BaseModel, Field


# One table cell: displayed value, source URL, and supporting quote.
class CellProvenance(BaseModel):
    value: str = Field(description="Text shown in this column")
    source_url: str = Field(description="Scraped page URL this cell cites")
    evidence: str = Field(
        description="Snippet from that page backing the value"
    )
    source_title: str | None = None


# One entity row: column ids mapped to provenance-wrapped values.
class EntityRow(BaseModel):
    cells: dict[str, CellProvenance]


class SearchResultItem(BaseModel):
    url: str
    title: str | None = None
    snippet: str | None = None


class AgenticSearchResponse(BaseModel):
    query: str
    columns: list[str]
    rows: list[EntityRow]
    sources_considered: list[SearchResultItem]
    notes: str | None = None
