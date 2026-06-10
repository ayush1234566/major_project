import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
USER_AGENT = "PROJECT-M-FACTCHECK/1.0 (contact@example.com)"

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "of", "to", "for",
    "and", "or", "with", "who", "what", "when", "where", "why", "how", "which", "that",
    "this", "these", "those", "it", "its", "their", "his", "her", "be", "been", "from",
}


def _emit(log, message: str) -> None:
    if log is None:
        print(message)
        return
    try:
        log(message)
    except Exception:
        print(message)


def _fetch_json(url: str, timeout: int = 10, retries: int = 2) -> dict:
    """Fetch JSON from URL with retry logic for HTTP 429 rate limiting."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries:
                # Rate limited — wait and retry with exponential backoff
                wait = 1.0 * (attempt + 1)
                time.sleep(wait)
                continue
            raise
        except Exception:
            raise


def _build_query_variants(query: str) -> list:
    """
    Build 2-3 high-quality search variants from a user query.
    
    Strategy: fewer, better queries to avoid Wikipedia rate limiting.
    
    For "Who was the first person to walk on the moon and what date did it happen?":
      1. "first person walk moon"   (content words — best signal)
      2. Full question              (Wikipedia's search handles natural language well)
    
    For "Who invented the telephone and what were the first words spoken on it?":
      1. "invented telephone first words spoken"
      2. Full question
    """
    base = (query or "").strip()
    if not base:
        return []

    # Extended stopwords: question words + filler verbs that add noise
    _question_words = {
        "who", "what", "when", "where", "why", "how", "which", "whom",
        "did", "does", "do", "can", "could", "would", "should", "will",
        "shall", "may", "might", "must", "happen", "happened", "tell",
        "explain", "describe", "name", "give", "list", "many", "much",
    }
    all_stop = _STOPWORDS | _question_words

    # Extract content words (no stopwords, no question words, len > 2)
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", base).lower()
    content_tokens = [t for t in cleaned.split() if len(t) > 2 and t not in all_stop]

    variants = []

    # Variant 1: Focused content words (highest signal for Wikipedia search)
    if content_tokens:
        # Use top 5 content words — enough to be specific, not too many to dilute
        variants.append(" ".join(content_tokens[:5]))

    # Variant 2: Proper nouns (highest signal for named entities)
    # e.g., "Neil Armstrong", "Alexander Graham Bell"
    title_tokens = re.findall(r"\b[A-Z][a-zA-Z0-9]+\b", base)
    # Filter out sentence-start word (often just "Who", "What", etc.)
    words = base.split()
    if title_tokens and words and title_tokens[0] == words[0]:
        title_tokens = title_tokens[1:]
    if title_tokens:
        variants.append(" ".join(title_tokens[:6]))

    # Variant 3: Full original query (Wikipedia can handle natural language)
    variants.append(base)

    # Deduplicate while preserving order
    deduped = []
    seen = set()
    for item in variants:
        key = item.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item.strip())
    return deduped


def search_wikipedia(query: str, limit: int = 4, timeout: int = 10) -> list:
    """Search Wikipedia with multiple query variants, rate-limit aware."""
    variants = _build_query_variants(query)
    if not variants:
        return []

    titles = []
    seen = set()
    per_variant_limit = max(2, min(limit, 5))

    for idx, variant in enumerate(variants):
        # Rate-limit protection: small delay between requests
        if idx > 0:
            time.sleep(0.3)

        params = {
            "action": "query",
            "list": "search",
            "srsearch": variant,
            "format": "json",
            "srlimit": per_variant_limit,
        }
        url = f"{WIKI_API_URL}?{urllib.parse.urlencode(params)}"
        try:
            payload = _fetch_json(url, timeout=timeout)
        except Exception:
            continue
        results = payload.get("query", {}).get("search", [])
        for item in results:
            title = item.get("title")
            if not title:
                continue
            norm = title.strip().lower()
            if norm in seen:
                continue
            seen.add(norm)
            titles.append(title)
            if len(titles) >= limit:
                return titles

        # Early stop: if we already have enough results, skip remaining variants
        if len(titles) >= limit:
            break

    return titles


def fetch_page_summary(title: str, timeout: int = 10) -> str:
    if not title:
        return ""
    url = WIKI_SUMMARY_URL + urllib.parse.quote(title, safe="")
    try:
        payload = _fetch_json(url, timeout=timeout)
    except Exception:
        return ""
    extract = payload.get("extract") or ""
    return extract.strip()


def fetch_wikipedia_evidence(query: str, limit: int = 4, log=None, call_tag: str = "A") -> tuple[str, list]:
    _emit(log, f"Wikipedia API Call {call_tag}: searching for pages...")
    titles = search_wikipedia(query, limit=limit)
    if not titles:
        _emit(log, f"Wikipedia API Call {call_tag}: no search results found.")
        return "", []

    blocks = []
    doc_index = 1
    for title in titles:
        summary = fetch_page_summary(title)
        if not summary:
            continue
        blocks.append(f"[DOC {doc_index}] Source: {title}\n{summary}")
        doc_index += 1

    if not blocks:
        _emit(log, f"Wikipedia API Call {call_tag}: no summaries available.")
        return "", []

    _emit(log, f"Wikipedia API Call {call_tag}: retrieved {len(blocks)} summaries.")
    return "\n\n".join(blocks), blocks
