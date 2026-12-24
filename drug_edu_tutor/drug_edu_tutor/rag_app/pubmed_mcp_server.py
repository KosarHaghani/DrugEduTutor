"""MCP server (stdio, JSON-RPC 2.0) exposing a PubMed search tool.

It queries the NCBI E-utilities API, prefers systematic reviews and reviews
from the last five years, and returns abstracts only.

Optional environment variables: NCBI_API_KEY (higher rate limit),
NCBI_EMAIL (NCBI asks API users to identify themselves), PUBMED_RECENT_DAYS.
"""

import json
import os
import xml.etree.ElementTree as ET

import requests
from mcp.server.mcpserver import MCPServer

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TIMEOUT_SECONDS = 20
RECENT_DAYS = int(os.environ.get("PUBMED_RECENT_DAYS", str(5 * 365)))

server = MCPServer("pubmed")


def _common_params() -> dict[str, str]:
    params = {"db": "pubmed", "tool": "drug_edu_tutor"}
    if os.environ.get("NCBI_API_KEY"):
        params["api_key"] = os.environ["NCBI_API_KEY"]
    if os.environ.get("NCBI_EMAIL"):
        params["email"] = os.environ["NCBI_EMAIL"]
    return params


def _search_ids(term: str, max_results: int) -> list[str]:
    params = _common_params() | {
        "term": term, "retmax": str(max_results), "retmode": "json", "sort": "relevance",
        "datetype": "pdat", "reldate": str(RECENT_DAYS),
    }
    response = requests.get(f"{EUTILS}/esearch.fcgi", params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()["esearchresult"]["idlist"]


def _fetch_abstracts(pmids: list[str]) -> list[dict[str, str]]:
    params = _common_params() | {"id": ",".join(pmids), "retmode": "xml"}
    response = requests.get(f"{EUTILS}/efetch.fcgi", params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    articles = []
    for node in ET.fromstring(response.content).iter("PubmedArticle"):
        pmid = node.findtext(".//PMID", default="")
        abstract = " ".join("".join(part.itertext()).strip() for part in node.iter("AbstractText"))
        title_node = node.find(".//ArticleTitle")
        articles.append({
            "pmid": pmid,
            "title": "".join(title_node.itertext()).strip() if title_node is not None else "",
            "journal": node.findtext(".//Journal/Title", default=""),
            "year": node.findtext(".//JournalIssue/PubDate/Year", default="")
            or node.findtext(".//JournalIssue/PubDate/MedlineDate", default="")[:4],
            "publication_types": ", ".join(t.text or "" for t in node.iter("PublicationType")),
            "abstract": abstract,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return [a for a in articles if a["abstract"]]


@server.tool()
def search_pubmed(query: str, max_results: int = 3) -> str:
    """Search PubMed for recent peer-reviewed literature. Systematic reviews and
    reviews from the last five years come first; other recent articles fill in
    when there are none. Returns a JSON list of abstracts."""
    pmids = _search_ids(f"({query}) AND (systematic[sb] OR review[pt])", max_results)
    if not pmids:
        pmids = _search_ids(query, max_results)
    return json.dumps(_fetch_abstracts(pmids) if pmids else [])


if __name__ == "__main__":
    server.run()
