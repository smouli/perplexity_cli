
#!/usr/bin/env python3
import os
import re
import json
import math
import asyncio
import random
import textwrap
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown
from rich import box
from dotenv import load_dotenv

import httpx
from urllib.parse import urlparse

import trafilatura
from bs4 import BeautifulSoup

# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional: BM25 for tie-breaks / backup
try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None

# Optional: Sentence transformers for embeddings and cross-encoder
try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
    import torch
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    SentenceTransformer = None
    CrossEncoder = None
    torch = None
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from openai import OpenAI

app = typer.Typer(add_completion=False)
console = Console()

# ----------------------------- Configuration -----------------------------

def load_config(config_path: str = "config.json") -> Dict:
    """Load configuration from JSON file."""
    config_file = Path(config_path)
    if not config_file.exists():
        # Return default configuration if file doesn't exist
        return {
            "ranking_methods": {
                "tfidf": {"enabled": True},
                "bm25": {"enabled": True},
                "embedding": {"enabled": True, "default_model": "all-MiniLM-L6-v2"},
                "cross-encoder": {"enabled": True, "default_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"}
            },
# REMOVED BY FEATURE FLAG DETECTOR:             "general": {"allow_fallback_to_enabled_methods": True}
        }
    
    try:
        with open(config_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        console.print(f"[yellow]Warning: Could not load config from {config_path}: {e}[/yellow]")
        console.print("[yellow]Using default configuration[/yellow]")
        return load_config.__defaults__[0] if hasattr(load_config, '__defaults__') else {}

# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: def is_method_enabled(config: Dict, method: str) -> bool:
    """Check if a ranking method is enabled in the configuration."""
    return config.get("ranking_methods", {}).get(method, {}).get("enabled", False)

# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: def get_enabled_methods(config: Dict) -> List[str]:
    """Get list of enabled ranking methods."""
    methods = []
    for method, settings in config.get("ranking_methods", {}).items():
        if settings.get("enabled", False):
            methods.append(method)
    return methods

def get_method_model(config: Dict, method: str) -> Optional[str]:
    """Get the configured model for embedding or cross-encoder methods."""
    method_config = config.get("ranking_methods", {}).get(method, {})
    return method_config.get("default_model")

def validate_method_availability(method: str, config: Dict) -> Tuple[bool, str]:
    """Validate if a method is available and enabled."""
# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR:     if not is_method_enabled(config, method):
# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR:         enabled_methods = get_enabled_methods(config)
# REMOVED BY FEATURE FLAG DETECTOR:         if config.get("general", {}).get("allow_fallback_to_enabled_methods", True) and enabled_methods:
            return False, f"Method '{method}' is disabled. Falling back to '{enabled_methods[0]}'"
        else:
            return False, f"Method '{method}' is disabled and no fallback is allowed"
    
    # Check dependencies
    if method == "bm25" and BM25Okapi is None:
        return False, "BM25 not available. Install with: pip install rank-bm25"
    elif method in ["embedding", "cross-encoder"] and not SENTENCE_TRANSFORMERS_AVAILABLE:
        return False, "Sentence transformers not available. Install with: pip install sentence-transformers torch"
    
    return True, ""

# ----------------------------- Utils -----------------------------

def set_seed(seed: Optional[int]):
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass

def strip_text(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()

def domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""

def safe_title(html: str) -> str:
    try:
        soup = BeautifulSoup(html, "html.parser")
        if soup.title and soup.title.string:
            return strip_text(soup.title.string)
    except Exception:
        pass
    return ""

def chunk_text(text: str, target_words: int = 800, overlap_words: int = 120) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+target_words]
        chunks.append(" ".join(chunk))
        if i + target_words >= len(words):
            break
        i += target_words - overlap_words
    return chunks

def dedupe_keep_order(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

# ----------------------------- Search -----------------------------

async def serpapi_search(query: str, api_key: str, num: int = 8) -> List[Dict]:
    """Use SerpAPI to get organic results. Returns list with keys: title, link, snippet."""
    params = {
        "engine": "google",
        "q": query,
        "num": num,
        "api_key": api_key,
    }
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get("https://serpapi.com/search.json", params=params)
        r.raise_for_status()
        data = r.json()
    results = []
    for item in data.get("organic_results", []):
        results.append({
            "title": item.get("title") or "",
            "link": item.get("link") or "",
            "snippet": item.get("snippet") or "",
        })
    return results

# ----------------------------- Fetch & Extract -----------------------------

async def fetch_url(url: str, client: httpx.AsyncClient) -> Tuple[str, str]:
    """Return (html, final_url)."""
    try:
        r = await client.get(url, follow_redirects=True)
        r.raise_for_status()
        return r.text, str(r.url)
    except Exception:
        return "", url

def extract_text(html: str, url: str) -> str:
    """Prefer trafilatura; fallback to simple extraction."""
    try:
        downloaded = trafilatura.extract(html, url=url, include_formatting=False, include_links=False)
        if downloaded and len(downloaded) > 500:
            return downloaded
    except Exception:
        pass
    # fallback
    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator=" ")
        return normalize_whitespace(text)
    except Exception:
        return ""

# ----------------------------- Rerank -----------------------------

def tfidf_rerank(query: str, passages: List[str], top_k: int = 8) -> List[int]:
    corpus = [query] + passages
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.9)
    X = vectorizer.fit_transform(corpus)
    q_vec = X[0:1]
    P = X[1:]
    sims = cosine_similarity(q_vec, P).flatten()
    ranked = list(reversed(sorted(range(len(passages)), key=lambda i: sims[i])))
    return ranked[:top_k]

def bm25_rerank(query: str, passages: List[str], top_k: int = 8) -> List[int]:
    """BM25-based reranking of passages."""
    if BM25Okapi is None:
        raise RuntimeError("BM25 not available. Install with: pip install rank-bm25")
    
    # Tokenize passages and query
    tokenized_passages = [passage.lower().split() for passage in passages]
    tokenized_query = query.lower().split()
    
    # Initialize BM25
    bm25 = BM25Okapi(tokenized_passages)
    
    # Get scores
    scores = bm25.get_scores(tokenized_query)
    
    # Sort by score (descending) and return top_k indices
    ranked = list(reversed(sorted(range(len(passages)), key=lambda i: scores[i])))
    return ranked[:top_k]

def embedding_rerank(query: str, passages: List[str], top_k: int = 8, model_name: Optional[str] = None) -> List[int]:
    """Embedding-based reranking using sentence transformers."""
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        raise RuntimeError("Sentence transformers not available. Install with: pip install sentence-transformers torch")
    
    # Use provided model or fallback to default
    if model_name is None:
        model_name = "all-MiniLM-L6-v2"
    
    # Load embedding model
    model = SentenceTransformer(model_name)
    
    # Encode query and passages
    query_embedding = model.encode([query])
    passage_embeddings = model.encode(passages)
    
    # Compute cosine similarities
    similarities = cosine_similarity(query_embedding, passage_embeddings).flatten()
    
    # Sort by similarity (descending) and return top_k indices
    ranked = list(reversed(sorted(range(len(passages)), key=lambda i: similarities[i])))
    return ranked[:top_k]

def cross_encoder_rerank(query: str, passages: List[str], top_k: int = 8, model_name: Optional[str] = None) -> List[int]:
    """Cross-encoder reranking for learned relevance scoring."""
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        raise RuntimeError("Sentence transformers not available. Install with: pip install sentence-transformers torch")
    
    # Use provided model or fallback to default
    if model_name is None:
        model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Load cross-encoder model
    model = CrossEncoder(model_name)
    
    # Create query-passage pairs
    pairs = [[query, passage] for passage in passages]
    
    # Get relevance scores
    scores = model.predict(pairs)
    
    # Sort by score (descending) and return top_k indices
    ranked = list(reversed(sorted(range(len(passages)), key=lambda i: scores[i])))
    return ranked[:top_k]

def rerank_passages(query: str, passages: List[str], top_k: int = 8, method: str = "tfidf", config: Optional[Dict] = None) -> List[int]:
    """Rerank passages using the specified method."""
    if method == "tfidf":
        return tfidf_rerank(query, passages, top_k)
    elif method == "bm25":
        return bm25_rerank(query, passages, top_k)
    elif method == "embedding":
        model_name = None
        if config:
            model_name = get_method_model(config, "embedding")
        return embedding_rerank(query, passages, top_k, model_name)
    elif method == "cross-encoder":
        model_name = None
        if config:
            model_name = get_method_model(config, "cross-encoder")
        return cross_encoder_rerank(query, passages, top_k, model_name)
    else:
        raise ValueError(f"Unknown ranking method: {method}. Choose 'tfidf', 'bm25', 'embedding', or 'cross-encoder'.")

# ----------------------------- LLM -----------------------------

def openai_client_from_env() -> OpenAI:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Missing OPENAI_API_KEY")
    return OpenAI(api_key=key, base_url=base)

def llm_answer(model: str, system: str, user: str, seed: Optional[int] = None) -> str:
    client = openai_client_from_env()
    # Lower temp if seed provided for reproducibility
    temperature = 0.2 if seed is not None else 0.5
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        top_p=1,
        seed=seed if seed is not None else None,
    )
    return resp.choices[0].message.content.strip()

# ----------------------------- Core pipeline -----------------------------

async def retrieve(query: str,
                   urls: List[str],
                   engine: str,
                   serpapi_key: Optional[str],
                   k_search: int = 8,
                   fetch_limit: int = 6) -> Tuple[List[Dict], List[Dict]]:
    """Return (search_hits, pages) where pages include url, title, text"""
    hits = []
    if urls:
        hits = [{"title": "", "link": u, "snippet": ""} for u in urls]
    elif engine == "serpapi":
        if not serpapi_key:
            raise RuntimeError("SERPAPI_API_KEY not set")
        hits = await serpapi_search(query, serpapi_key, num=k_search)
    else:
        raise RuntimeError(f"Unknown engine: {engine}")

    # Fetch top hits (limit)
    take = hits[:fetch_limit]
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, headers={"User-Agent": "Perplexity-CLI/0.1"}) as client:
        tasks = [fetch_url(h["link"], client) for h in take]
        results = await asyncio.gather(*tasks)

    pages = []
    for h, (html, final_url) in zip(take, results):
        if not html:
            continue
        text = extract_text(html, final_url)
        if len(text) < 500:
            continue
        pages.append({
            "url": final_url,
            "title": safe_title(html) or h.get("title") or final_url,
            "text": text,
        })
    return hits, pages

def build_prompt(query: str, ranked_passages: List[Tuple[int, int, str, str, str]]) -> Tuple[str, str]:
    """
    ranked_passages: list of (source_index, passage_index_within_source, passage_text, url, title)
    Returns (system, user) prompt strings.
    """
    numbered_sources = {}
    for i, (_, _, _, url, title) in enumerate(ranked_passages, start=1):
        if url not in numbered_sources:
            numbered_sources[url] = {"num": len(numbered_sources) + 1, "title": title}

    # Compose short source pack
    source_blocks = []
    for (src_idx, p_idx, p_text, url, title) in ranked_passages:
        s_num = numbered_sources[url]["num"]
        snippet = textwrap.shorten(p_text, width=900, placeholder=" ...")
        block = f"[{s_num}] {title}\n{snippet}\n(URL: {url})"
        source_blocks.append(block)

    system = (
        "You are a careful research assistant. Answer the user's question using ONLY the provided sources.\n"
        "Use bracketed numeric citations like [1], [2–3] after the sentences they support. "
        "If the answer is uncertain, say so and suggest what would help clarify."
    )

    user = f"Question: {query}\n\nSources:\n\n" + "\n\n".join(source_blocks) + "\n\n" + \
           "Write a concise answer (5–10 sentences). Always include citations."
    return system, user

def diversify_by_domain(items: List[Tuple[int, float, str, str, str]], max_per_domain: int = 2) -> List[Tuple[int, float, str, str, str]]:
    """
    items: (source_idx, score, passage, url, title)
    Keep at most max_per_domain per hostname.
    """
    out = []
    counts = {}
    for src_idx, score, passage, url, title in items:
        d = domain(url)
        c = counts.get(d, 0)
        if c < max_per_domain:
            out.append((src_idx, score, passage, url, title))
            counts[d] = c + 1
    return out

# ----------------------------- CLI -----------------------------

@app.command()
def main(
    query: str = typer.Argument(..., help="Your question."),
    urls: List[str] = typer.Option(None, "--url", help="Use specific URL(s) instead of search.", clamp=False),
    engine: str = typer.Option("serpapi", help="Search engine (serpapi)"),
    k_search: int = typer.Option(8, help="Number of search results to fetch."),
    fetch_limit: int = typer.Option(6, help="Max pages to download & analyze."),
    passages_per_page: int = typer.Option(4, help="How many passages to keep per page."),
    top_passages: int = typer.Option(8, help="How many top passages to send to the LLM."),
    ranker: str = typer.Option("tfidf", help="Ranking method: 'tfidf', 'bm25', 'embedding', or 'cross-encoder'."),
    model: str = typer.Option(os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), help="OpenAI (or compatible) model."),
    show_results: bool = typer.Option(False, help="Print search results table."),
    show_passages: bool = typer.Option(False, help="Print selected passages table."),
    seed: Optional[int] = typer.Option(None, help="Random seed for reproducibility."),
    trace: Optional[str] = typer.Option(None, help="Write a JSON trace to this file."),
    config_path: str = typer.Option("config.json", help="Path to configuration file."),
):
    """
    A minimal Perplexity-like CLI: search → fetch → rerank → answer with citations.
    """
    load_dotenv()
    set_seed(seed)

    # Load configuration
    config = load_config(config_path)
    
    # Validate ranker parameter and check if it's enabled
    valid_rankers = ["tfidf", "bm25", "embedding", "cross-encoder"]
    if ranker not in valid_rankers:
        console.print(f"[red]Invalid ranker:[/red] {ranker}. Choose from: {', '.join(valid_rankers)}")
        raise typer.Exit(code=1)
    
    # Check if the requested method is available and enabled
    is_available, message = validate_method_availability(ranker, config)
    if not is_available:
# REMOVED BY FEATURE FLAG DETECTOR:         if config.get("general", {}).get("allow_fallback_to_enabled_methods", True):
# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR:             enabled_methods = get_enabled_methods(config)
            if enabled_methods:
                console.print(f"[yellow]{message}[/yellow]")
                ranker = enabled_methods[0]  # Use first enabled method as fallback
                console.print(f"[yellow]Using '{ranker}' instead[/yellow]")
            else:
                console.print(f"[red]No ranking methods are enabled in configuration![/red]")
                raise typer.Exit(code=1)
        else:
            console.print(f"[red]{message}[/red]")
            raise typer.Exit(code=1)

    serpapi_key = os.environ.get("SERPAPI_API_KEY")
    try:
        hits, pages = asyncio.run(retrieve(query, urls, engine, serpapi_key, k_search, fetch_limit))
    except Exception as e:
        console.print(f"[red]Search/retrieval error:[/red] {e}")
        raise typer.Exit(code=1)

    if show_results:
        table = Table(title="Top Search Hits", box=box.SIMPLE_HEAVY)
        table.add_column("#", style="bold")
        table.add_column("Title", overflow="fold", max_width=60)
        table.add_column("URL", overflow="fold", max_width=80)
        table.add_column("Snippet", overflow="fold", max_width=80)
        for i, h in enumerate(hits, start=1):
            table.add_row(str(i), h.get("title") or "", h.get("link") or "", h.get("snippet") or "")
        console.print(table)

    if not pages:
        console.print("[yellow]No pages fetched. Try different query or URLs.[/yellow]")
        raise typer.Exit(code=1)

    # Build passages
    passages = []
    src_map = []
    for si, page in enumerate(pages):
        chunks = chunk_text(page["text"], target_words=800, overlap_words=120)
        # Keep leading chunks (heuristic); could rerank per-page first
        chunks = chunks[:max(1, passages_per_page)]
        for pi, ch in enumerate(chunks):
            passages.append(ch)
            src_map.append((si, pi))

    # Rerank globally using selected method
    try:
        ranked_idx = rerank_passages(query, passages, top_k=min(top_passages, len(passages)), method=ranker, config=config)
    except Exception as e:
        console.print(f"[red]Ranking error:[/red] {e}")
        raise typer.Exit(code=1)
    ranked_items = []
    for idx in ranked_idx:
        si, pi = src_map[idx]
        page = pages[si]
        ranked_items.append((si, 1.0, passages[idx], page["url"], page["title"]))

    # Diversity by domain
    ranked_items = diversify_by_domain(ranked_items, max_per_domain=2)

    # Rebuild ranked_passages list with consistent ordering
    ranked_passages = []
    for si, score, passage, url, title in ranked_items[:top_passages]:
        ranked_passages.append((si, 0, passage, url, title))

    if show_passages:
        ptab = Table(title="Passages Selected", box=box.SIMPLE_HEAVY)
        ptab.add_column("#", style="bold")
        ptab.add_column("Source URL", overflow="fold", max_width=60)
        ptab.add_column("Preview", overflow="fold", max_width=80)
        for i, (_, _, ptext, url, _) in enumerate(ranked_passages, start=1):
            preview = textwrap.shorten(ptext, width=160, placeholder=" ...")
            ptab.add_row(f"[{i}]", url, preview)
        console.print(ptab)

    # Build prompts
    system, user = build_prompt(query, ranked_passages)

    # LLM
    try:
        answer = llm_answer(model=model, system=system, user=user, seed=seed)
    except Exception as e:
        console.print(f"[red]LLM error:[/red] {e}")
        raise typer.Exit(code=1)

    # Map numbers → URLs
    url_order = []
    seen = set()
    for (_, _, _, url, title) in ranked_passages:
        if url not in seen:
            seen.add(url)
            url_order.append((url, title))

    # Render
    console.print(Panel.fit(f"[bold cyan]Question[/bold cyan]\n{query}", border_style="cyan"))
    console.print(Panel(Markdown(answer), title="Answer", border_style="green"))

    # Bibliography
    biblio = Table(title="Citations", box=box.SIMPLE_HEAVY)
    biblio.add_column("#", style="bold")
    biblio.add_column("Title/URL", overflow="fold", max_width=100)
    for i, (u, t) in enumerate(url_order, start=1):
        label = t if t else u
        biblio.add_row(f"[{i}]", f"{label}\n{u}")
    console.print(biblio)

    # Optional trace
    if trace:
        payload = {
            "query": query,
            "hits": hits,
            "pages": [{"url": p["url"], "title": p["title"]} for p in pages],
            "ranked_urls": [{"num": i+1, "url": u, "title": t} for i, (u, t) in enumerate(url_order)],
            "ranker": ranker,
            "model": model,
            "timestamp": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        }
        with open(trace, "w") as f:
            json.dump(payload, f, indent=2)
        console.print(f"[dim]Trace written to {trace}[/dim]")

if __name__ == "__main__":
    app()
