"""
ngram.py - N-gram language model for autocomplete suggestions
"""
import re
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional
from utils import tokenize


# Seed corpus covering popular search topics
SEED_CORPUS = [
    # Tech
    "how to install python on windows",
    "how to install python on mac",
    "python tutorial for beginners",
    "python machine learning tutorial",
    "python data science libraries",
    "best programming languages 2024",
    "how to learn programming fast",
    "javascript tutorial for beginners",
    "react js tutorial",
    "node js tutorial",
    "how to build a website",
    "web development tutorial",
    "html css javascript tutorial",
    "django tutorial python",
    "flask tutorial python",
    "tensorflow tutorial",
    "pytorch deep learning",
    "machine learning algorithms explained",
    "deep learning neural networks",
    "artificial intelligence future",
    "chatgpt how to use",
    "openai api tutorial",
    "github tutorial for beginners",
    "git commands cheat sheet",
    "docker tutorial for beginners",
    "kubernetes tutorial",
    "aws tutorial for beginners",
    "cloud computing explained",
    "cybersecurity for beginners",
    "ethical hacking tutorial",
    "sql tutorial for beginners",
    "postgresql vs mysql",
    "mongodb tutorial",
    "how to make money online",
    "best programming books",
    "computer science degree worth it",
    "software engineering salary",
    # Science
    "how does the human brain work",
    "what is quantum computing",
    "how does machine learning work",
    "climate change effects on earth",
    "how to cure cancer latest research",
    "space exploration latest news",
    "black hole what is it",
    "how does the internet work",
    "what is blockchain technology",
    "how does wifi work",
    "solar system planets facts",
    "evolution theory explained",
    "how vaccines work science",
    # General popular searches
    "best movies 2024",
    "best TV shows to watch",
    "best restaurants near me",
    "weather forecast today",
    "news today latest",
    "stock market today",
    "bitcoin price today",
    "best laptops 2024",
    "best smartphones 2024",
    "how to lose weight fast",
    "healthy diet plan",
    "workout routine for beginners",
    "meditation for beginners",
    "how to sleep better",
    "how to reduce stress",
    "mental health tips",
    "travel destinations 2024",
    "best places to visit in india",
    "visa application process",
    "how to apply for passport",
    # Education
    "how to study effectively",
    "memory techniques for studying",
    "best online courses",
    "coursera vs udemy",
    "how to write a resume",
    "job interview tips",
    "how to negotiate salary",
    "freelancing for beginners",
    # Finance
    "how to invest in stocks",
    "mutual funds for beginners",
    "how to save money tips",
    "personal finance tips",
    "credit card tips",
    "how to get out of debt",
    "real estate investment",
    "cryptocurrency guide",
    # India-specific
    "aadhaar card download",
    "pan card apply online",
    "income tax return filing",
    "upsc preparation tips",
    "jee advanced preparation",
    "neet exam tips",
    "ias officer salary",
    "top engineering colleges india",
    "top medical colleges india",
    "iit admission process",
    "hyderabad tourist places",
    "bangalore it companies",
    "mumbai weather today",
    "delhi metro route",
    "chennai food places",
    "kolkata famous places",
]


class NGramModel:
    """
    N-gram language model supporting unigram, bigram, and trigram predictions.
    Used for real-time autocomplete suggestions.
    """

    def __init__(self):
        self.unigrams: Counter = Counter()
        self.bigrams: Dict[str, Counter] = defaultdict(Counter)
        self.trigrams: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        self.prefix_index: Dict[str, List[str]] = defaultdict(list)
        self._build_from_corpus(SEED_CORPUS)

    def _build_from_corpus(self, corpus: List[str]):
        """Build n-gram model from corpus sentences."""
        all_queries = list(corpus)
        for sentence in all_queries:
            tokens = tokenize(sentence)
            if not tokens:
                continue
            # Index full query for prefix matching
            self._index_query(sentence, tokens)
            # Unigrams
            for token in tokens:
                self.unigrams[token] += 1
            # Bigrams
            for i in range(len(tokens) - 1):
                self.bigrams[tokens[i]][tokens[i + 1]] += 1
            # Trigrams
            for i in range(len(tokens) - 2):
                key = (tokens[i], tokens[i + 1])
                self.trigrams[key][tokens[i + 2]] += 1

    def _index_query(self, query: str, tokens: List[str]):
        """Index a query string by all its prefixes for fast lookup."""
        query_lower = query.lower().strip()
        # Index by each prefix length
        for i in range(1, len(query_lower) + 1):
            prefix = query_lower[:i]
            if query_lower not in self.prefix_index[prefix]:
                self.prefix_index[prefix].append(query_lower)

    def add_query(self, query: str):
        """Add a new user query to update the model."""
        tokens = tokenize(query)
        if not tokens:
            return
        self._index_query(query.lower().strip(), tokens)
        for token in tokens:
            self.unigrams[token] += 1
        for i in range(len(tokens) - 1):
            self.bigrams[tokens[i]][tokens[i + 1]] += 1
        for i in range(len(tokens) - 2):
            key = (tokens[i], tokens[i + 1])
            self.trigrams[key][tokens[i + 2]] += 1

    def predict_next_word(self, context: List[str], top_n: int = 5) -> List[str]:
        """
        Predict the next word given context using trigram > bigram > unigram backoff.
        """
        predictions = Counter()
        if len(context) >= 2:
            key = (context[-2], context[-1])
            if key in self.trigrams:
                predictions.update(self.trigrams[key])
        if len(context) >= 1:
            key = context[-1]
            if key in self.bigrams:
                for word, count in self.bigrams[key].items():
                    predictions[word] += count * 0.4  # lower weight for bigram
        # Unigram fallback
        for word, count in self.unigrams.most_common(20):
            predictions[word] += count * 0.1
        return [w for w, _ in predictions.most_common(top_n)]

    def get_suggestions(self, partial_query: str, top_n: int = 5) -> List[str]:
        """
        Main autocomplete method. Returns full query suggestions.
        Handles both prefix matching and next-word prediction.
        """
        if not partial_query or not partial_query.strip():
            return []

        partial_query = partial_query.lower().strip()
        suggestions = []

        # 1. Prefix match against indexed queries
        prefix_matches = self.prefix_index.get(partial_query, [])
        # Sort by length (shorter = more likely match)
        prefix_matches = sorted(prefix_matches, key=len)
        suggestions.extend(prefix_matches[:top_n])

        # 2. If not enough, try next-word prediction
        if len(suggestions) < top_n:
            tokens = tokenize(partial_query)
            if tokens:
                next_words = self.predict_next_word(tokens, top_n=top_n * 2)
                # Build complete suggestions: partial_query + predicted word
                for word in next_words:
                    candidate = partial_query + " " + word
                    if candidate not in suggestions:
                        suggestions.append(candidate)
                    if len(suggestions) >= top_n:
                        break

        # 3. If still not enough, partial word prefix matching on last token
        if len(suggestions) < top_n:
            tokens = tokenize(partial_query)
            if tokens:
                last_token = tokens[-1]
                context = " ".join(tokens[:-1])
                # Find unigrams starting with last_token
                matching = [
                    w for w in self.unigrams
                    if w.startswith(last_token) and w != last_token
                ]
                matching = sorted(matching, key=lambda w: -self.unigrams[w])
                for word in matching[:top_n]:
                    if context:
                        candidate = context + " " + word
                    else:
                        candidate = word
                    if candidate not in suggestions:
                        suggestions.append(candidate)
                    if len(suggestions) >= top_n:
                        break

        # Deduplicate while preserving order
        seen = set()
        final = []
        for s in suggestions:
            if s not in seen and s != partial_query:
                seen.add(s)
                final.append(s)

        return final[:top_n]
