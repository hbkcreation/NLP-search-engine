"""
api.py - Google Custom Search API integration with caching
"""
import os
import requests
import hashlib
import json
import time
from typing import List, Dict, Optional
import streamlit as st


def _make_cache_key(query: str) -> str:
    """Generate a stable cache key for a query."""
    return hashlib.md5(query.lower().strip().encode()).hexdigest()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_search_results(
    query: str,
    api_key: str,
    cx: str,
    num_results: int = 10,
) -> Dict:
    """
    Fetch results from Google Custom Search API.
    Results are cached for 1 hour via Streamlit's cache.

    Returns dict with keys:
        - results: List of result dicts (title, link, snippet)
        - error: Optional error message
        - total_results: Total estimated results count
    """
    api_key = api_key or os.getenv("GOOGLE_API_KEY", "")
    cx = cx or os.getenv("GOOGLE_CSE_ID", "")

    if not api_key or not cx:
        return {
            "results": _get_demo_results(query),
            "error": None,
            "total_results": 10,
            "demo_mode": True,
        }

    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": api_key,
        "cx": cx,
        "q": query,
        "num": min(num_results, 10),  # API max per request is 10
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        if "error" in data:
            return {
                "results": [],
                "error": f"API Error: {data['error'].get('message', 'Unknown error')}",
                "total_results": 0,
                "demo_mode": False,
            }

        items = data.get("items", [])
        results = []
        for item in items:
            results.append({
                "title": item.get("title", "No title"),
                "link": item.get("link", "#"),
                "snippet": item.get("snippet", "No description available."),
                "displayLink": item.get("displayLink", ""),
            })

        total = int(
            data.get("searchInformation", {})
                .get("totalResults", len(results))
        )

        return {
            "results": results,
            "error": None,
            "total_results": total,
            "demo_mode": False,
        }

    except requests.exceptions.Timeout:
        return {
            "results": [],
            "error": "Request timed out. Please try again.",
            "total_results": 0,
            "demo_mode": False,
        }
    except requests.exceptions.ConnectionError:
        return {
            "results": _get_demo_results(query),
            "error": "Connection error. Showing demo results.",
            "total_results": 10,
            "demo_mode": True,
        }
    except requests.exceptions.HTTPError as e:
        status = response.status_code
        if status == 403:
            msg = "API key invalid or quota exceeded."
        elif status == 429:
            msg = "Rate limit reached. Please wait before searching again."
        else:
            msg = f"HTTP {status}: {str(e)}"
        return {
            "results": _get_demo_results(query),
            "error": f"{msg} Showing demo results.",
            "total_results": 10,
            "demo_mode": True,
        }
    except Exception as e:
        return {
            "results": _get_demo_results(query),
            "error": f"Unexpected error: {str(e)}. Showing demo results.",
            "total_results": 10,
            "demo_mode": True,
        }


def _get_demo_results(query: str) -> List[Dict]:
    """
    Return realistic demo results when API is unavailable.
    This ensures the app works end-to-end even without API keys.
    """
    q = query.lower()
    base_results = [
        {
            "title": f"{query.title()} - Wikipedia",
            "link": f"https://en.wikipedia.org/wiki/{query.replace(' ', '_')}",
            "snippet": f"Comprehensive overview of {query}. Wikipedia provides free, reliable information on {query} including history, details, and references.",
            "displayLink": "en.wikipedia.org",
        },
        {
            "title": f"What is {query}? A Complete Guide",
            "link": f"https://www.investopedia.com/terms/{query[0]}/{query.replace(' ', '-')}.asp",
            "snippet": f"Learn everything about {query}. This complete guide covers definitions, examples, and practical applications of {query} for beginners and experts.",
            "displayLink": "investopedia.com",
        },
        {
            "title": f"{query.title()} Tutorial - GeeksforGeeks",
            "link": f"https://www.geeksforgeeks.org/{query.replace(' ', '-')}/",
            "snippet": f"Step-by-step tutorial on {query}. GeeksforGeeks provides well-explained solutions to computer science and programming concepts related to {query}.",
            "displayLink": "geeksforgeeks.org",
        },
        {
            "title": f"Learn {query.title()} - YouTube",
            "link": f"https://www.youtube.com/results?search_query={query.replace(' ', '+')}",
            "snippet": f"Explore thousands of videos about {query} on YouTube. Watch expert tutorials, lectures, and demonstrations for all skill levels.",
            "displayLink": "youtube.com",
        },
        {
            "title": f"{query.title()} - Stack Overflow",
            "link": f"https://stackoverflow.com/search?q={query.replace(' ', '+')}",
            "snippet": f"Find answers to common questions about {query} on Stack Overflow. Community-driven Q&A with thousands of expert responses.",
            "displayLink": "stackoverflow.com",
        },
        {
            "title": f"Top {query.title()} Resources and Tools",
            "link": f"https://github.com/search?q={query.replace(' ', '+')}",
            "snippet": f"Browse open source projects, code repositories, and tools related to {query} on GitHub. Explore popular repositories, issues, and contributions.",
            "displayLink": "github.com",
        },
        {
            "title": f"{query.title()} News & Updates 2024",
            "link": f"https://techcrunch.com/?s={query.replace(' ', '+')}",
            "snippet": f"Stay updated on the latest developments in {query}. TechCrunch covers breaking news, analysis, and trends about {query}.",
            "displayLink": "techcrunch.com",
        },
        {
            "title": f"{query.title()} — Medium",
            "link": f"https://medium.com/search?q={query.replace(' ', '%20')}",
            "snippet": f"Read in-depth articles and essays about {query} on Medium. Expert writers share knowledge, insights, and personal experiences.",
            "displayLink": "medium.com",
        },
        {
            "title": f"Understanding {query.title()} — Reddit Community",
            "link": f"https://www.reddit.com/search/?q={query.replace(' ', '+')}",
            "snippet": f"Join the discussion about {query} on Reddit. Find community opinions, experiences, recommendations, and debates around {query}.",
            "displayLink": "reddit.com",
        },
        {
            "title": f"{query.title()} Documentation & Reference",
            "link": f"https://docs.python.org/3/search.html?q={query.replace(' ', '+')}",
            "snippet": f"Official documentation and technical reference for {query}. Includes API specifications, examples, and integration guides.",
            "displayLink": "docs.python.org",
        },
    ]
    return base_results
