"""
Wikipedia lookup tool for factual information retrieval.
"""

import json
import urllib.request
import urllib.parse
from langchain_core.tools import tool


@tool
def wikipedia_search(query: str, sentences: int = 5) -> str:
    """
    Look up a topic on Wikipedia and return a concise summary.
    Best for factual information about people, places, events, and concepts.

    Args:
        query: Topic to search for on Wikipedia.
        sentences: Number of summary sentences to return (default 5).

    Returns:
        Wikipedia summary text or an error message.
    """
    try:
        # Search for the best matching page
        search_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": 1,
            })
        )
        req = urllib.request.Request(search_url, headers={"User-Agent": "AutonomousAgent/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            search_data = json.loads(resp.read())

        hits = search_data.get("query", {}).get("search", [])
        if not hits:
            return f"No Wikipedia article found for: {query}"

        title = hits[0]["title"]

        # Fetch the extract
        extract_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({
                "action": "query",
                "prop": "extracts",
                "exsentences": sentences,
                "exintro": True,
                "explaintext": True,
                "titles": title,
                "format": "json",
            })
        )
        req2 = urllib.request.Request(extract_url, headers={"User-Agent": "AutonomousAgent/1.0"})
        with urllib.request.urlopen(req2, timeout=10) as resp:
            extract_data = json.loads(resp.read())

        pages = extract_data.get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "").strip()
            if extract:
                return f"**{title}**\n\n{extract}"

        return f"Found page '{title}' but could not extract content."

    except Exception as e:
        return f"[ERROR] Wikipedia lookup failed: {e}"
