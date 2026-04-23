# NLPSearch — Google-like Search Engine with NLP

A full-featured search engine with a Google-style UI, N-gram autocomplete, and NLP-based result ranking.

## Features

- **Google-style UI** — Clean, minimal interface built with Streamlit
- **Real-time autocomplete** — N-gram language model (unigram + bigram + trigram)
- **Prefix matching** — Handles partial words instantly
- **Google Custom Search API** — Fetches live results (or shows realistic demo results)
- **NLP Re-ranking** — TF-IDF cosine similarity + keyword overlap + title boost + URL signals
- **Caching** — API results cached for 1 hour
- **Error handling** — Graceful fallback to demo mode

## File Structure

```
search_engine/
├── app.py          # Streamlit UI (Google-like interface)
├── ngram.py        # N-gram language model for autocomplete
├── api.py          # Google Custom Search API integration
├── ranker.py       # NLP ranking logic (TF-IDF, keyword overlap)
├── utils.py        # Text preprocessing utilities
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

The app opens at http://localhost:8501

### 3. (Optional) Add Google API credentials

In the sidebar:
- Enter your **Google API Key** from [Google Cloud Console](https://console.cloud.google.com/)
- Enter your **Search Engine ID (CX)** from [Programmable Search Engine](https://programmablesearchengine.google.com/)

You can also set environment variables so the app loads them automatically:

Windows PowerShell:
```powershell
$env:GOOGLE_API_KEY = "AIzaSyC07aAXccGEllUpEpeMGp8QxnLTheqAcFg"
$env:GOOGLE_CSE_ID = "d1fa67af506a64e0a"
```

macOS/Linux:
```bash
export GOOGLE_API_KEY="AIzaSyC07aAXccGEllUpEpeMGp8QxnLTheqAcFg"
export GOOGLE_CSE_ID="d1fa67af506a64e0a"
```

Without credentials, the app runs in **demo mode** with realistic placeholder results.

## Getting Google Custom Search API Keys

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Enable **Custom Search API**
3. Create an API key under **Credentials**
4. Go to [Programmable Search Engine](https://programmablesearchengine.google.com/)
5. Create a new search engine → copy the **Search Engine ID (cx)**

Free tier: 100 queries/day

## NLP Architecture

### Autocomplete (ngram.py)
- Builds unigram, bigram, trigram frequency tables from a seed corpus
- Prefix index for O(1) lookup of full query suggestions
- Next-word prediction with trigram → bigram → unigram backoff
- Updates dynamically as users search

### Ranking (ranker.py)
- **TF-IDF (35%)** — Cosine similarity between query and result text
- **Keyword Overlap (25%)** — Jaccard + coverage score
- **Title Boost (30%)** — Query terms in title weighted 2x
- **URL Relevance (10%)** — Query terms in domain/URL
