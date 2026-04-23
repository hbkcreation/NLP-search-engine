"""
ranker.py - NLP-based result ranking using TF-IDF + keyword overlap
"""
import math
import re
from typing import List, Dict, Tuple
from utils import tokenize, preprocess, STOPWORDS


def compute_tfidf_similarity(query: str, documents: List[str]) -> List[float]:
    """
    Compute TF-IDF cosine similarity between query and each document.
    Pure Python implementation (no sklearn dependency for portability).
    """
    # Tokenize everything
    query_tokens = preprocess(query, remove_stops=True)
    doc_tokens_list = [preprocess(doc, remove_stops=True) for doc in documents]

    if not query_tokens:
        return [0.0] * len(documents)

    # Build vocabulary
    vocab = set(query_tokens)
    for doc_tokens in doc_tokens_list:
        vocab.update(doc_tokens)
    vocab = list(vocab)
    vocab_index = {w: i for i, w in enumerate(vocab)}

    n_docs = len(documents) + 1  # +1 for the query

    # Compute document frequency (including query as a doc)
    all_token_lists = [query_tokens] + doc_tokens_list
    df = {}
    for token_list in all_token_lists:
        for token in set(token_list):
            df[token] = df.get(token, 0) + 1

    def tfidf_vector(tokens: List[str]) -> Dict[int, float]:
        """Compute TF-IDF vector for a token list."""
        tf = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        total = len(tokens) if tokens else 1
        vec = {}
        for token, count in tf.items():
            if token in vocab_index:
                tf_val = count / total
                idf_val = math.log((n_docs + 1) / (df.get(token, 0) + 1)) + 1
                vec[vocab_index[token]] = tf_val * idf_val
        return vec

    def cosine_similarity(vec_a: Dict[int, float], vec_b: Dict[int, float]) -> float:
        """Cosine similarity between two sparse vectors."""
        dot = sum(vec_a.get(i, 0) * vec_b.get(i, 0) for i in set(vec_a) | set(vec_b))
        norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
        norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    query_vec = tfidf_vector(query_tokens)
    similarities = []
    for doc_tokens in doc_tokens_list:
        doc_vec = tfidf_vector(doc_tokens)
        sim = cosine_similarity(query_vec, doc_vec)
        similarities.append(sim)

    return similarities


def compute_keyword_overlap(query: str, documents: List[str]) -> List[float]:
    """
    Jaccard-like keyword overlap score between query and each document.
    """
    query_tokens = set(preprocess(query, remove_stops=True))
    if not query_tokens:
        return [0.0] * len(documents)

    scores = []
    for doc in documents:
        doc_tokens = set(preprocess(doc, remove_stops=True))
        if not doc_tokens:
            scores.append(0.0)
            continue
        intersection = query_tokens & doc_tokens
        union = query_tokens | doc_tokens
        jaccard = len(intersection) / len(union) if union else 0.0
        # Also reward coverage: how many query terms appear in doc
        coverage = len(intersection) / len(query_tokens)
        scores.append(0.5 * jaccard + 0.5 * coverage)

    return scores


def compute_title_boost(query: str, results: List[Dict]) -> List[float]:
    """
    Boost results where query terms appear in the title.
    Title matches are generally very relevant.
    """
    query_tokens = set(preprocess(query, remove_stops=False))
    scores = []
    for result in results:
        title_tokens = set(preprocess(result.get("title", ""), remove_stops=False))
        snippet_tokens = set(preprocess(result.get("snippet", ""), remove_stops=False))
        title_overlap = len(query_tokens & title_tokens)
        snippet_overlap = len(query_tokens & snippet_tokens)
        # Normalize
        max_possible = len(query_tokens) if query_tokens else 1
        score = (title_overlap * 2 + snippet_overlap) / (max_possible * 3)
        scores.append(min(score, 1.0))
    return scores


def compute_url_relevance(query: str, results: List[Dict]) -> List[float]:
    """
    Check if query terms appear in the URL/domain (slight boost).
    """
    query_tokens = preprocess(query, remove_stops=True)
    scores = []
    for result in results:
        url = result.get("link", "").lower()
        display = result.get("displayLink", "").lower()
        combined = url + " " + display
        url_tokens = re.findall(r"[a-z0-9]+", combined)
        matches = sum(1 for t in query_tokens if t in url_tokens)
        score = matches / len(query_tokens) if query_tokens else 0.0
        scores.append(min(score, 1.0))
    return scores


def rank_results(query: str, results: List[Dict]) -> List[Dict]:
    """
    Main ranking function. Combines multiple NLP signals to re-rank results.

    Weights:
    - TF-IDF cosine similarity: 35%
    - Keyword overlap: 25%
    - Title boost: 30%
    - URL relevance: 10%
    """
    if not results:
        return []

    if not query.strip():
        return results

    # Build document text for each result
    documents = [
        f"{r.get('title', '')} {r.get('snippet', '')} {r.get('displayLink', '')}"
        for r in results
    ]

    # Compute individual scores
    tfidf_scores = compute_tfidf_similarity(query, documents)
    keyword_scores = compute_keyword_overlap(query, documents)
    title_scores = compute_title_boost(query, results)
    url_scores = compute_url_relevance(query, results)

    # Combine with weights
    WEIGHTS = {
        "tfidf": 0.35,
        "keyword": 0.25,
        "title": 0.30,
        "url": 0.10,
    }

    scored_results = []
    for i, result in enumerate(results):
        combined_score = (
            WEIGHTS["tfidf"] * tfidf_scores[i]
            + WEIGHTS["keyword"] * keyword_scores[i]
            + WEIGHTS["title"] * title_scores[i]
            + WEIGHTS["url"] * url_scores[i]
        )
        result_copy = dict(result)
        result_copy["_score"] = combined_score
        result_copy["_tfidf"] = tfidf_scores[i]
        result_copy["_keyword"] = keyword_scores[i]
        result_copy["_title"] = title_scores[i]
        scored_results.append(result_copy)

    # Sort by combined score (descending)
    scored_results.sort(key=lambda x: x["_score"], reverse=True)

    return scored_results
