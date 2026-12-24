"""Calls the PubMed MCP server over stdio and returns its abstracts."""

import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

SERVER_SCRIPT = Path(__file__).with_name("pubmed_mcp_server.py")


@dataclass(frozen=True)
class PubMedArticle:
    pmid: str
    title: str
    journal: str
    year: str
    publication_types: str
    abstract: str
    url: str


class PubMedUnavailable(RuntimeError):
    pass


async def _call(query: str, max_results: int) -> list[PubMedArticle]:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)], env=dict(os.environ))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("search_pubmed", {"query": query, "max_results": max_results})
    text = "".join(block.text for block in result.content if block.type == "text")
    if result.is_error:
        raise PubMedUnavailable(text or "PubMed tool returned an error")
    return [PubMedArticle(**item) for item in json.loads(text)]


def search_pubmed(query: str, max_results: int) -> list[PubMedArticle]:
    try:
        return asyncio.run(_call(query, max_results))
    except PubMedUnavailable:
        raise
    except Exception as exc:  # network, subprocess or protocol failure
        raise PubMedUnavailable(f"{type(exc).__name__}: {exc}") from exc
