"""
app.py - Google-like Search Engine with NLP features
Run: streamlit run app.py
"""
import os
import streamlit as st
import time
from ngram import NGramModel
from api import fetch_search_results
from ranker import rank_results
from utils import highlight_query_terms

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NLPSearch",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# CSS – Google-like style
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Product+Sans:wght@400;700&family=Roboto:wght@300;400;500;700&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Roboto', Arial, sans-serif;
    background: #ffffff;
}

/* Hide default Streamlit chrome */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
.block-container {
    padding-top: 0 !important;
    max-width: 900px;
}

/* ── Logo ── */
.logo-container {
    text-align: center;
    padding: 60px 0 24px 0;
}
.logo-text {
    font-size: 72px;
    font-weight: 700;
    letter-spacing: -2px;
    user-select: none;
}
.logo-g  { color: #4285F4; }
.logo-o1 { color: #EA4335; }
.logo-o2 { color: #FBBC05; }
.logo-g2 { color: #4285F4; }
.logo-l  { color: #34A853; }
.logo-e  { color: #EA4335; }
.logo-sub {
    font-size: 13px;
    color: #888;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: -6px;
}

/* ── Search box wrapper ── */
.search-wrapper {
    max-width: 640px;
    margin: 0 auto 6px auto;
    position: relative;
}

/* Override Streamlit text_input */
div[data-testid="stTextInput"] {
    max-width: 640px;
    margin: 0 auto;
}
div[data-testid="stTextInput"] > div > div > input {
    border: 1px solid #dfe1e5 !important;
    border-radius: 24px !important;
    padding: 14px 52px 14px 22px !important;
    font-size: 16px !important;
    box-shadow: none !important;
    height: 50px !important;
    color: #202124 !important;
    background: #fff !important;
    transition: box-shadow 0.2s ease;
}
div[data-testid="stTextInput"] > div > div > input:hover,
div[data-testid="stTextInput"] > div > div > input:focus {
    box-shadow: 0 1px 6px rgba(32,33,36,.28) !important;
    border-color: transparent !important;
    outline: none !important;
}
div[data-testid="stTextInput"] > div {
    border: none !important;
}

/* ── Autocomplete dropdown ── */
.autocomplete-dropdown {
    max-width: 640px;
    margin: -4px auto 0 auto;
    background: #fff;
    border: 1px solid #dfe1e5;
    border-top: none;
    border-radius: 0 0 24px 24px;
    box-shadow: 0 4px 6px rgba(32,33,36,.28);
    overflow: hidden;
    z-index: 9999;
}
.autocomplete-item {
    padding: 10px 22px;
    font-size: 14px;
    color: #202124;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 12px;
    transition: background 0.12s;
}
.autocomplete-item:hover {
    background: #f8f8f8;
}
.autocomplete-icon {
    color: #9aa0a6;
    font-size: 16px;
    flex-shrink: 0;
}
.autocomplete-text {
    flex: 1;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.autocomplete-arrow {
    color: #9aa0a6;
    font-size: 13px;
    transform: rotate(-45deg);
    flex-shrink: 0;
}

/* ── Search buttons ── */
.search-buttons {
    text-align: center;
    margin: 18px 0 0 0;
    display: flex;
    justify-content: center;
    gap: 10px;
}
div[data-testid="stButton"] > button {
    background: #f8f9fa !important;
    border: 1px solid #f8f9fa !important;
    border-radius: 4px !important;
    color: #3c4043 !important;
    font-size: 14px !important;
    padding: 0 16px !important;
    height: 36px !important;
    cursor: pointer !important;
    font-family: 'Roboto', sans-serif !important;
    transition: box-shadow 0.15s, border-color 0.15s !important;
    white-space: nowrap;
}
div[data-testid="stButton"] > button:hover {
    box-shadow: 0 1px 1px rgba(0,0,0,.1) !important;
    background: #f8f9fa !important;
    border-color: #dadce0 !important;
    color: #202124 !important;
}

/* ── Results divider ── */
.results-divider {
    border: none;
    border-top: 1px solid #ebebeb;
    margin: 16px 0 12px 0;
}

/* ── Stats bar ── */
.stats-bar {
    font-size: 13px;
    color: #70757a;
    margin-bottom: 20px;
    padding-left: 2px;
}

/* ── Result card ── */
.result-card {
    margin-bottom: 28px;
    max-width: 680px;
}
.result-url-line {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 2px;
}
.result-favicon {
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #e8eaed;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 10px;
    color: #5f6368;
    flex-shrink: 0;
}
.result-url {
    font-size: 13px;
    color: #202124;
    line-height: 20px;
}
.result-display-url {
    font-size: 12px;
    color: #70757a;
}
.result-title {
    font-size: 20px;
    color: #1a0dab;
    line-height: 1.3;
    margin: 2px 0 4px 0;
    font-weight: 400;
    text-decoration: none;
    cursor: pointer;
}
.result-title:hover {
    text-decoration: underline;
}
.result-snippet {
    font-size: 14px;
    color: #4d5156;
    line-height: 1.57;
}

/* ── Error / Info boxes ── */
.error-box {
    background: #fce8e6;
    border-left: 4px solid #d93025;
    border-radius: 4px;
    padding: 12px 16px;
    font-size: 14px;
    color: #c5221f;
    margin: 16px 0;
}
.demo-badge {
    display: inline-block;
    background: #e8f0fe;
    color: #1a73e8;
    font-size: 11px;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 10px;
    margin-left: 8px;
    vertical-align: middle;
}

/* ── Sidebar API config ── */
.sidebar-header {
    font-size: 15px;
    font-weight: 500;
    color: #202124;
    margin-bottom: 8px;
}
.sidebar-hint {
    font-size: 12px;
    color: #70757a;
    margin-bottom: 12px;
    line-height: 1.5;
}

/* ── Spinner override ── */
div[data-testid="stSpinner"] {
    text-align: center;
}

/* ── Related suggestions ── */
.related-searches {
    margin-top: 32px;
    padding: 20px;
    background: #f8f9fa;
    border-radius: 8px;
}
.related-title {
    font-size: 20px;
    color: #202124;
    font-weight: 400;
    margin-bottom: 14px;
}
.related-chip {
    display: inline-block;
    background: #fff;
    border: 1px solid #dfe1e5;
    border-radius: 16px;
    padding: 8px 16px;
    font-size: 14px;
    color: #202124;
    margin: 4px 6px 4px 0;
    cursor: pointer;
    transition: box-shadow 0.15s;
}
.related-chip:hover {
    box-shadow: 0 1px 3px rgba(0,0,0,.2);
}

/* ── Footer ── */
.search-footer {
    text-align: center;
    padding: 20px 0;
    border-top: 1px solid #ebebeb;
    margin-top: 40px;
    font-size: 13px;
    color: #70757a;
}

/* ── Streamlit selectbox hack for suggestion click ── */
div[data-testid="stSelectbox"] select {
    border-radius: 0 0 24px 24px !important;
    border-top: none !important;
    font-size: 14px !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────
if "ngram_model" not in st.session_state:
    st.session_state.ngram_model = NGramModel()

if "search_results" not in st.session_state:
    st.session_state.search_results = []

if "current_query" not in st.session_state:
    st.session_state.current_query = ""

if "has_searched" not in st.session_state:
    st.session_state.has_searched = False

if "selected_suggestion" not in st.session_state:
    st.session_state.selected_suggestion = ""

if "search_time" not in st.session_state:
    st.session_state.search_time = 0.0


# ─────────────────────────────────────────────
# Sidebar – API Configuration
# ─────────────────────────────────────────────
env_api_key = os.getenv("GOOGLE_API_KEY", "")
env_cx_id = os.getenv("GOOGLE_CSE_ID", "")

with st.sidebar:
    st.markdown('<div class="sidebar-header">⚙️ API Configuration</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-hint">'
        'Optional: Enter your Google Custom Search credentials to fetch live results. '
        'If set, environment variables are loaded automatically.<br><br>'
        '<a href="https://programmablesearchengine.google.com/" target="_blank">Get API Key →</a>'
        '</div>',
        unsafe_allow_html=True,
    )
    api_key = st.text_input(
        "Google API Key",
        value=env_api_key,
        type="password",
        placeholder="AIza...",
        help="Google Custom Search API key",
    )
    cx_id = st.text_input(
        "Search Engine ID (CX)",
        value=env_cx_id,
        placeholder="017576662512468239146:...",
        help="Custom Search Engine ID from Google",
    )
    num_results = st.slider("Results per search", 5, 10, 10)
    show_scores = st.checkbox("Show NLP scores", value=False)
    st.markdown("---")
    st.markdown(
        "**NLP Engine**\n\n"
        "- N-gram autocomplete (uni+bi+trigram)\n"
        "- TF-IDF cosine ranking\n"
        "- Keyword overlap scoring\n"
        "- Title & URL boost signals"
    )


# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────
def do_search(query: str):
    """Execute search and update session state."""
    if not query.strip():
        return
    st.session_state.current_query = query.strip()
    st.session_state.has_searched = True
    # Add query to n-gram model to improve future suggestions
    st.session_state.ngram_model.add_query(query)


def get_suggestions(partial: str) -> list:
    """Get autocomplete suggestions from n-gram model."""
    if not partial or len(partial) < 2:
        return []
    return st.session_state.ngram_model.get_suggestions(partial, top_n=5)


def render_favicon(display_link: str) -> str:
    """Generate a simple colored circle favicon."""
    colors = ["#4285F4", "#EA4335", "#34A853", "#FBBC05", "#9C27B0", "#00BCD4"]
    letter = display_link[0].upper() if display_link else "W"
    color = colors[ord(letter.lower()) % len(colors)]
    return f'<div class="result-favicon" style="background:{color};color:#fff;">{letter}</div>'


def render_result_card(result: dict, index: int, query: str, show_scores: bool):
    """Render a single search result card."""
    title = result.get("title", "No title")
    link = result.get("link", "#")
    snippet = highlight_query_terms(result.get("snippet", ""), query, max_len=220)
    display_link = result.get("displayLink", link[:40])
    favicon = render_favicon(display_link)

    score_html = ""
    if show_scores:
        score = result.get("_score", 0)
        tfidf = result.get("_tfidf", 0)
        kw = result.get("_keyword", 0)
        ti = result.get("_title", 0)
        score_html = (
            f'<div style="font-size:11px;color:#9aa0a6;margin-top:4px;">'
            f'Score: {score:.3f} | TF-IDF: {tfidf:.3f} | KW: {kw:.3f} | Title: {ti:.3f}'
            f'</div>'
        )

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-url-line">
                {favicon}
                <div>
                    <div class="result-url">{display_link}</div>
                    <div class="result-display-url">{link[:60]}{'...' if len(link) > 60 else ''}</div>
                </div>
            </div>
            <a href="{link}" target="_blank" class="result-title">{title}</a>
            <div class="result-snippet">{snippet}</div>
            {score_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# HOMEPAGE (no search yet)
# ─────────────────────────────────────────────
if not st.session_state.has_searched:
    # Logo
    st.markdown("""
    <div class="logo-container">
        <div class="logo-text">
            <span class="logo-g">N</span><span class="logo-o1">L</span><span class="logo-o2">P</span><span class="logo-g2">S</span><span class="logo-l">e</span><span class="logo-e">arch</span>
        </div>
        <div class="logo-sub">AI-Powered Search Engine</div>
    </div>
    """, unsafe_allow_html=True)

    # Search input
    query_input = st.text_input(
        label="search",
        placeholder="Search anything...",
        label_visibility="collapsed",
        key="homepage_query",
    )

    # Autocomplete suggestions
    if query_input and len(query_input) >= 2:
        suggestions = get_suggestions(query_input)
        if suggestions:
            suggestion_html = '<div class="autocomplete-dropdown">'
            for sug in suggestions:
                suggestion_html += (
                    f'<div class="autocomplete-item">'
                    f'<span class="autocomplete-icon">🔍</span>'
                    f'<span class="autocomplete-text">{sug}</span>'
                    f'<span class="autocomplete-arrow">↗</span>'
                    f'</div>'
                )
            suggestion_html += "</div>"
            st.markdown(suggestion_html, unsafe_allow_html=True)

            # Clickable suggestions via selectbox
            chosen = st.selectbox(
                "Select suggestion",
                options=[""] + suggestions,
                label_visibility="collapsed",
                key="suggestion_select_home",
            )
            if chosen:
                do_search(chosen)
                st.rerun()

    # Search buttons
    col1, col2, col3 = st.columns([2, 2, 2])
    with col2:
        if st.button("🔍  NLPSearch", use_container_width=True):
            q = query_input or st.session_state.get("suggestion_select_home", "")
            if q.strip():
                do_search(q)
                st.rerun()

    # Trending searches
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div style="text-align:center;color:#70757a;font-size:13px;margin-bottom:10px;">Try searching for</div>',
        unsafe_allow_html=True,
    )
    trending = [
        "python machine learning", "how does AI work",
        "best programming language", "climate change solutions",
        "quantum computing explained", "web development tutorial",
    ]
    chips_html = '<div style="text-align:center;">'
    for t in trending:
        chips_html += f'<span class="related-chip">{t}</span>'
    chips_html += "</div>"
    st.markdown(chips_html, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# RESULTS PAGE
# ─────────────────────────────────────────────
else:
    query = st.session_state.current_query

    # ── Compact header with logo + search bar ──
    col_logo, col_input = st.columns([1, 6])
    with col_logo:
        st.markdown(
            '<div style="padding-top:10px;font-size:26px;font-weight:700;cursor:pointer;">'
            '<span style="color:#4285F4">N</span>'
            '<span style="color:#EA4335">L</span>'
            '<span style="color:#FBBC05">P</span>'
            '<span style="color:#34A853">S</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("↩", help="Back to home"):
            st.session_state.has_searched = False
            st.session_state.search_results = []
            st.session_state.current_query = ""
            st.rerun()

    with col_input:
        new_query = st.text_input(
            label="search",
            value=query,
            label_visibility="collapsed",
            key="results_query",
        )
        # Autocomplete on results page too
        if new_query and new_query != query and len(new_query) >= 2:
            suggestions = get_suggestions(new_query)
            if suggestions:
                sug_html = '<div class="autocomplete-dropdown">'
                for sug in suggestions:
                    sug_html += (
                        f'<div class="autocomplete-item">'
                        f'<span class="autocomplete-icon">🔍</span>'
                        f'<span class="autocomplete-text">{sug}</span>'
                        f'<span class="autocomplete-arrow">↗</span>'
                        f'</div>'
                    )
                sug_html += "</div>"
                st.markdown(sug_html, unsafe_allow_html=True)

                chosen2 = st.selectbox(
                    "Select suggestion",
                    options=[""] + suggestions,
                    label_visibility="collapsed",
                    key="suggestion_select_results",
                )
                if chosen2:
                    do_search(chosen2)
                    st.rerun()

        if new_query.strip() and new_query != query:
            if st.button("Search", key="re_search"):
                do_search(new_query)
                st.rerun()

    st.markdown('<hr class="results-divider">', unsafe_allow_html=True)

    # ── Fetch & rank results ──
    with st.spinner("Searching..."):
        t0 = time.time()
        api_response = fetch_search_results(
            query=query,
            api_key=api_key or "",
            cx=cx_id or "",
            num_results=num_results,
        )
        raw_results = api_response.get("results", [])
        ranked_results = rank_results(query, raw_results)
        elapsed = time.time() - t0
        st.session_state.search_results = ranked_results
        st.session_state.search_time = elapsed

    # ── Error banner ──
    if api_response.get("error"):
        st.markdown(
            f'<div class="error-box">⚠️ {api_response["error"]}</div>',
            unsafe_allow_html=True,
        )

    # ── Stats bar ──
    total = api_response.get("total_results", len(ranked_results))
    demo_badge = '<span class="demo-badge">DEMO MODE</span>' if api_response.get("demo_mode") else ""
    if ranked_results:
        st.markdown(
            f'<div class="stats-bar">'
            f'About {total:,} results ({elapsed:.2f} seconds) — '
            f'NLP re-ranked {len(ranked_results)} results{demo_badge}'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Results ──
    if ranked_results:
        for i, result in enumerate(ranked_results):
            render_result_card(result, i, query, show_scores)
    else:
        st.markdown("""
        <div style="text-align:center;padding:60px 0;">
            <div style="font-size:48px;">🔍</div>
            <div style="font-size:18px;color:#202124;margin:16px 0 8px 0;">No results found</div>
            <div style="font-size:14px;color:#70757a;">
                Try different keywords or check your spelling.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Related searches ──
    if ranked_results:
        suggestions_for_related = get_suggestions(query)
        if suggestions_for_related:
            chips = "".join(
                f'<span class="related-chip">{s}</span>'
                for s in suggestions_for_related[:6]
            )
            st.markdown(
                f'<div class="related-searches">'
                f'<div class="related-title">Related searches</div>'
                f'{chips}'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Footer ──
    st.markdown(
        '<div class="search-footer">'
        'NLPSearch · Built with Streamlit · N-gram Autocomplete · TF-IDF Ranking'
        '</div>',
        unsafe_allow_html=True,
    )
