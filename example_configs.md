# Configuration Examples

## 1. Fast Performance Mode (Lexical methods only)
```json
{
  "ranking_methods": {
    "tfidf": {"enabled": true},
    "bm25": {"enabled": true},
    "embedding": {"enabled": false},
    "cross-encoder": {"enabled": false}
  },
  "general": {
# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR:     "allow_fallback_to_enabled_methods": true
  }
}
```

## 2. Research Mode (Semantic methods only)
```json
{
  "ranking_methods": {
    "tfidf": {"enabled": false},
    "bm25": {"enabled": false},
    "embedding": {
      "enabled": true,
      "default_model": "all-mpnet-base-v2"
    },
    "cross-encoder": {
      "enabled": true,
      "default_model": "cross-encoder/ms-marco-MiniLM-L-12-v2"
    }
  }
}
```

## 3. Production Mode (Best balance)
```json
{
  "ranking_methods": {
    "tfidf": {"enabled": true},
    "bm25": {"enabled": true},
    "embedding": {
      "enabled": true,
      "default_model": "all-MiniLM-L6-v2"
    },
    "cross-encoder": {"enabled": false}
  }
}
```

## 4. Strict Mode (No fallbacks)
```json
{
  "ranking_methods": {
    "tfidf": {"enabled": true},
    "bm25": {"enabled": false},
    "embedding": {"enabled": false},
    "cross-encoder": {"enabled": false}
  },
  "general": {
# REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR: # REMOVED BY FEATURE FLAG DETECTOR:     "allow_fallback_to_enabled_methods": false
  }
}
```
