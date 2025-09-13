
# Perplexity-Style CLI (Python)

A tiny CLI that searches the web, retrieves content, reranks passages, and asks an LLM to answer with citations — in your terminal.

https://www.perplexity.ai/

## Features
- **Search** via SerpAPI (default) or direct URL(s)
- **Async fetch + clean** web pages (trafilatura)
- **Multiple ranking methods**: TF-IDF, BM25, embeddings, or cross-encoder reranking
- **Configurable feature flags** to enable/disable ranking methods and models
- **LLM answer with bracketed citations** (e.g., [1], [3])
- **Deterministic output** option with `--seed`
- **JSON trace** for debugging provenance

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...           # required (any OpenAI-compatible endpoint also works)
export SERPAPI_API_KEY=...          # required if you use --engine serpapi
```

Ask a question:

```bash
python perplex_cli.py "What are the key differences between OLED and QLED TVs?"
```

Specify a different model (defaults to `gpt-4o-mini`):

```bash
python perplex_cli.py "Explain the Haber-Bosch process" --model gpt-4o
```

Use specific URLs instead of search:

```bash
python perplex_cli.py "Summarize their stance on privacy" --url https://openai.com/policies/privacy https://deepmind.google/terms/privacy/
```

Show top search hits and passages used:

```bash
python perplex_cli.py "Why is the sky blue?" --show-results --show-passages
```

Save a machine-readable trace:

```bash
python perplex_cli.py "Carbon border adjustment mechanism" --trace trace.json
```

Reproducibility (seed governs sampling temperature + tie-breakers):

```bash
python perplex_cli.py "History of Kubernetes" --seed 123
```

Use different ranking methods for benchmarking:

```bash
# Lexical ranking methods
python perplex_cli.py "What is quantum computing?" --ranker tfidf
python perplex_cli.py "What is quantum computing?" --ranker bm25

# Semantic ranking methods (requires: pip install sentence-transformers torch)
python perplex_cli.py "What is quantum computing?" --ranker embedding
python perplex_cli.py "What is quantum computing?" --ranker cross-encoder
```

For benchmarking, use the `--trace` option to save detailed results:

```bash
python perplex_cli.py "What is quantum computing?" --ranker tfidf --trace results_tfidf.json
python perplex_cli.py "What is quantum computing?" --ranker bm25 --trace results_bm25.json
python perplex_cli.py "What is quantum computing?" --ranker embedding --trace results_embedding.json
python perplex_cli.py "What is quantum computing?" --ranker cross-encoder --trace results_cross.json
```

## Configuration

The tool supports a flexible configuration system using a `config.json` file to control which ranking methods are enabled and which models to use for embedding and cross-encoder methods.

### Creating a Configuration File

Create a `config.json` file in the project root:

```json
{
  "ranking_methods": {
    "tfidf": {
      "enabled": true,
      "description": "Term Frequency-Inverse Document Frequency ranking"
    },
    "bm25": {
      "enabled": true,
      "description": "BM25 probabilistic ranking function"
    },
    "embedding": {
      "enabled": true,
      "description": "Semantic similarity using sentence embeddings",
      "model_options": [
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2",
        "multi-qa-MiniLM-L6-cos-v1",
        "all-MiniLM-L12-v2"
      ],
      "default_model": "all-MiniLM-L6-v2"
    },
    "cross-encoder": {
      "enabled": true,
      "description": "Learned relevance scoring with cross-encoder models",
      "model_options": [
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "cross-encoder/ms-marco-MiniLM-L-12-v2",
        "cross-encoder/ms-marco-TinyBERT-L-2-v2",
        "cross-encoder/stsb-distilroberta-base"
      ],
      "default_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"
    }
  },
  "general": {
    "allow_fallback_to_enabled_methods": true,
    "description": "If requested method is disabled, fallback to first enabled method"
  }
}
```

### Configuration Options

- **enabled**: Boolean flag to enable/disable each ranking method
- **default_model**: For embedding and cross-encoder methods, specifies which model to use
- **model_options**: Available model choices (for documentation purposes)
- **allow_fallback_to_enabled_methods**: If true, automatically falls back to an enabled method if the requested method is disabled

### Using Configuration

Specify a custom config file:

```bash
python perplex_cli.py "Your question" --config-path my_config.json
```

If no config file is provided, the tool uses default settings with all methods enabled.

### Feature Flag Examples

Disable expensive methods for faster performance:

```json
{
  "ranking_methods": {
    "tfidf": {"enabled": true},
    "bm25": {"enabled": true}, 
    "embedding": {"enabled": false},
    "cross-encoder": {"enabled": false}
  }
}
```

Use only semantic methods:

```json
{
  "ranking_methods": {
    "tfidf": {"enabled": false},
    "bm25": {"enabled": false},
    "embedding": {"enabled": true, "default_model": "all-mpnet-base-v2"},
    "cross-encoder": {"enabled": true, "default_model": "cross-encoder/ms-marco-MiniLM-L-12-v2"}
  }
}
```

## How it works

1. **Search** with SerpAPI for the query to get candidate URLs (or take `--url` input directly).
2. **Fetch & extract** page content concurrently using `httpx` + `trafilatura`.
3. **Chunk** pages into ~800-word overlapping passages.
4. **Rerank** passages vs. the query using your chosen method (TF-IDF, BM25, embeddings, or cross-encoder).
5. **Assemble sources**: pick top-N from distinct domains for diversity.
6. **Prompt an LLM** with a system and user message that includes numbered sources and short passages, instructing the model to cite like `[1]`, `[2-3]`.
7. **Render**: print search hits, the synthesized answer, and a bibliography mapping numbers → URLs/titles.

## Ranking Methods

The tool supports four different ranking methods for passage reranking, all configurable via feature flags:

| Method | Type | Speed | Quality | Dependencies | Configurable Models |
|--------|------|-------|---------|--------------|-------------------|
| **tfidf** | Lexical | Fast | Good | Built-in | No |
| **bm25** | Lexical | Fast | Good | rank-bm25 | No |
| **embedding** | Semantic | Medium | Better | sentence-transformers, torch | Yes (multiple options) |
| **cross-encoder** | Learned | Slow | Best | sentence-transformers, torch | Yes (multiple options) |

- **TF-IDF**: Classic term frequency-inverse document frequency with cosine similarity
- **BM25**: Improved probabilistic ranking function, often better than TF-IDF
- **Embedding**: Uses sentence transformers to encode query and passages, computes semantic similarity (configurable models)
- **Cross-encoder**: Learned reranker that jointly encodes query-passage pairs for relevance scoring (configurable models)

Each method can be enabled/disabled through the configuration file, and embedding/cross-encoder methods support configurable model selection.

## Design choices & tradeoffs

- **Multiple ranking options** for evaluation: lexical (TF-IDF, BM25) vs semantic (embeddings) vs learned (cross-encoder).
- **TF‑IDF default** keeps setup lightweight and avoids additional dependencies for basic usage.
- **Simple relevance diversification** (distinct-domain heuristic) to avoid overfitting to one site.
- **Trafilatura** provides robust boilerplate removal vs. naive HTML stripping.
- **Async IO** keeps fetch latency low.

## Given more time
- Add **learned reranking** (e.g., `bge-reranker-large`) with local ONNX.
- Implement **fast embeddings** + ANN index for longer contexts.
- Add **streaming** (token-by-token) output and a **TUI** (Textual) mode.
- Integrate more **search providers** (Tavily, Bing, Google Custom Search).
- Add **source de-duplication** + near-duplicate detection.
- Add **browser screenshot** support & PDF parsing for richer sources.
- Add **web QA guards**: contradictory sources, uncertainty scoring, and auto “can’t find” responses.
- Ship a **Dockerfile** and **CI**.

## Recording
Use any screen recorder (QuickTime on macOS is fine). Show:
1. Running a query
2. Seeing search hits
3. Seeing the final answer with citations
4. Opening one of the cited URLs

## License
MIT
`