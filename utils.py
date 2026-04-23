"""
utils.py - Text preprocessing and utility functions
"""
import re
import string
from typing import List


# Common English stopwords (lightweight, no NLTK required)
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need", "dare",
    "used", "ought", "this", "that", "these", "those", "i", "you", "he",
    "she", "it", "we", "they", "what", "which", "who", "whom", "when",
    "where", "why", "how", "all", "each", "every", "both", "few", "more",
    "most", "other", "some", "such", "no", "not", "only", "same", "so",
    "than", "too", "very", "just", "as", "if", "then", "because", "about",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "once", "its",
    "also", "up", "down", "my", "your", "his", "her", "our", "their",
}


def tokenize(text: str) -> List[str]:
    """Lowercase and tokenize text into words."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    return tokens


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove stopwords from token list."""
    return [t for t in tokens if t not in STOPWORDS]


def preprocess(text: str, remove_stops: bool = True) -> List[str]:
    """Full preprocessing pipeline."""
    tokens = tokenize(text)
    if remove_stops:
        tokens = remove_stopwords(tokens)
    return tokens


def clean_text(text: str) -> str:
    """Clean and normalize text for display."""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_keywords(text: str, top_n: int = 10) -> List[str]:
    """Extract the most relevant keywords from text."""
    tokens = preprocess(text, remove_stops=True)
    # Simple frequency-based extraction
    freq = {}
    for token in tokens:
        if len(token) > 2:
            freq[token] = freq.get(token, 0) + 1
    sorted_tokens = sorted(freq, key=lambda x: freq[x], reverse=True)
    return sorted_tokens[:top_n]


def highlight_query_terms(snippet: str, query: str, max_len: int = 200) -> str:
    """Truncate snippet and mark query terms."""
    if len(snippet) > max_len:
        snippet = snippet[:max_len] + "..."
    return snippet
