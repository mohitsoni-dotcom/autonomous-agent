"""
Web search tool — uses Tavily API (primary) with DuckDuckGo fallback.
"""

import json
import urllib.request
import urllib.parse
from langchain_core.tools import tool
from config.settings import settings


def _tavily_search(query: str, max_results: int = 5) -> list[dict]:
    """Call the Tavily Search API."""
    if not settings.TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY not set")

    url = "https://api.tavily.com/search"
    payload = json.dumps({
        "api_key": settings.TAVILY_API_KEY,
        "query": query,
        "max_results": max_results,
        "include_answer": True,
        "include_raw_content": False,
    }).encode()

    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())

    results = []
    if data.get("answer"):
        results.append({"title": "Direct Answer", "content": data["answer"], "url": ""})
    for r in data.get("results", []):
        results.append({
            "title": r.get("title", ""),
            "content": r.get("content", "")[:800],
            "url": r.get("url", ""),
        })
    return results


def _duckduckgo_search(query: str, max_results: int = 5) -> list[dict]:
    """Fallback: DuckDuckGo Instant Answers API (no key required)."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
    req = urllib.request.Request(url, headers={"User-Agent": "AutonomousAgent/1.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read())

    results = []
    if data.get("AbstractText"):
        results.append({
            "title": data.get("Heading", "Summary"),
            "content": data["AbstractText"],
            "url": data.get("AbstractURL", ""),
        })
    for topic in data.get("RelatedTopics", [])[:max_results]:
        if isinstance(topic, dict) and topic.get("Text"):
            results.append({
                "title": topic.get("Text", "")[:80],
                "content": topic.get("Text", ""),
                "url": topic.get("FirstURL", ""),
            })
    return results or [{"title": "No results", "content": f"No results found for: {query}", "url": ""}]


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web for up-to-date information on any topic.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (default 5).

    Returns:
        Formatted string of search results with titles, snippets, and URLs.
    """
    try:
        if settings.TAVILY_API_KEY:
            results = _tavily_search(query, max_results)
        else:
            results = _duckduckgo_search(query, max_results)
    except Exception as e:
        # Always try fallback
        try:
            results = _duckduckgo_search(query, max_results)
        except Exception:
            return f"Search failed: {e}"

    if not results:
        return "No results found."

    formatted = []
    for i, r in enumerate(results, 1):
        formatted.append(f"[{i}] {r['title']}\n{r['content']}\nURL: {r['url']}")
    return "\n\n".join(formatted)
