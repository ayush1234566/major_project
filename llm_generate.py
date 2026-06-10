import json
import re
import warnings
import networkx as nx
from langchain_ollama import OllamaLLM
from wiki_api import fetch_wikipedia_evidence

warnings.filterwarnings("ignore")

FALLBACK_ANSWER = "I do not have enough information to answer this based on the retrieved evidence."
FEVER_PATH = "fever/train.jsonl"

_FEVER_CLAIMS = None

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "of", "to", "for",
    "and", "or", "with", "who", "what", "when", "where", "why", "how", "which", "that",
    "this", "these", "those", "it", "its", "their", "his", "her", "be", "been", "from",
    "do", "does", "did", "has", "have", "had", "not", "but", "about", "can", "will",
}

# ==========================================
# TEXT SANITIZATION & LOGGING
# ==========================================
def _sanitize_answer(raw_text: str) -> str:
    text = (raw_text or "").strip()
    text = text.replace("```", " ").replace('"""', " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else FALLBACK_ANSWER

def _emit(log, message: str) -> None:
    if log is None:
        print(message)
        return
    try:
        log(message)
    except Exception:
        print(message)

def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))

def _content_words(text: str) -> set:
    """Extract meaningful content words (no stopwords, length > 2)."""
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2 and w not in _STOPWORDS}

# ==========================================
# FEVER DATASET RETRIEVAL (For benchmark)
# ==========================================
def _load_fever_claims(path: str = FEVER_PATH, max_claims: int | None = None) -> list:
    global _FEVER_CLAIMS
    if _FEVER_CLAIMS is not None:
        return _FEVER_CLAIMS

    claims = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                claim = str(obj.get("claim", "")).strip()
                if not claim:
                    continue
                claims.append({
                    "claim": claim,
                    "tokens": _tokenize(claim),
                })
                if max_claims and len(claims) >= max_claims:
                    break
    except FileNotFoundError:
        print(f"⚠️ FEVER file not found at {path}")
        claims = []

    _FEVER_CLAIMS = claims
    return claims

def _rank_fever_claims(query: str, claims: list, top_k: int = 5, min_overlap: int = 2) -> list:
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    if len(query_tokens) <= 2:
        min_overlap = 1

    scored = []
    for item in claims:
        overlap = len(query_tokens & item["tokens"])
        if overlap >= min_overlap:
            scored.append((overlap, item["claim"]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [claim for _, claim in scored[:top_k]]

# ==========================================
# KNOWLEDGE GRAPH & GENERATION
# ==========================================
def extract_knowledge_graph_with_confidence(text, llm, confidence_threshold=80, log=None):
    _emit(log, "Extracting entities and computing confidence scores...")
    
    extraction_prompt = f"""Extract the top 5 most important factual relationships from the following text. 
Format them EXACTLY like this: Subject | Relationship | Object | Confidence_Score_0_to_100
Example: Narendra Modi | is | Prime Minister of India | 95

TEXT:
{text[:2000]} 

RELATIONSHIPS:
"""
    try:
        response = llm.invoke(extraction_prompt)
        
        G = nx.DiGraph()
        trusted_facts = []
        dropped_facts = 0
        
        lines = response.split("\n")
        for line in lines:
            if "|" in line:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) == 4:
                    subject, relationship, obj, score_str = parts
                    try:
                        score = int(score_str.replace('%', '').strip())
                    except ValueError:
                        score = 0
                        
                    if score >= confidence_threshold:
                        G.add_edge(subject, obj, label=relationship, weight=score)
                        trusted_facts.append(
                            f"✅ TRUSTED GRAPH FACT (Score: {score}, Source: retrieved_evidence): "
                            f"{subject} -> {relationship} -> {obj}"
                        )
                    else:
                        dropped_facts += 1
                        print(f"FILTERED LOW-CONFIDENCE FACT (Score: {score}): {subject} -> {relationship} -> {obj}")
        
        _emit(log, f"Built trusted graph with {len(G.edges)} high-confidence relationships.")
        return "\n".join(trusted_facts)
        
    except Exception as e:
        print(f"⚠️ Graph extraction failed: {e}")
        return "No graph available."


def evidence_is_relevant(query: str, evidence: str) -> bool:
    """Check if the evidence actually addresses the query topic.
    
    Requires BOTH:
    - At least 2 content word matches (avoids single-word false positives)
    - At least 40% of query content words found in evidence
    
    This prevents generic Wikipedia articles (e.g. 'Breakfast') from
    falsely matching personal queries (e.g. 'What did I eat for breakfast today?').
    """
    query_words = _content_words(query)
    evidence_lower = evidence.lower()
    if not query_words:
        return False
    matches = sum(1 for w in query_words if w in evidence_lower)
    # Need at least 2 matching content words AND 40% overlap
    return matches >= 2 and (matches / len(query_words)) >= 0.4


# ==========================================
# MAIN GENERATION FUNCTION
# ==========================================
def generate_rag_answer(query, test_type="General", log=None):
    print(f"\nInitializing Step 5: Evidence Retrieval & LLM Generation (Mode: {test_type})...\n")

    print("Connecting to local LLM for generation...")
    try:
        llm = OllamaLLM(model="llama3")
    except Exception as e:
        print(f"❌ Failed to initialize OllamaLLM: {e}")
        return "ERROR", "ERROR"

    # ==========================================
    # ADAPTIVE ROUTING: FEVER vs Wikipedia API
    # ==========================================
    formatted_blocks = []
    
    if test_type == "FEVER_Refusal_Test":
        _emit(log, "Searching FEVER claims for benchmark evidence...")
        claims = _load_fever_claims()
        if not claims:
            return FALLBACK_ANSWER, "FEVER file missing or empty."
            
        top_claims = _rank_fever_claims(query, claims, top_k=6, min_overlap=2)
        if not top_claims:
            return FALLBACK_ANSWER, "No sufficiently relevant FEVER claims found."
            
        for idx, claim in enumerate(top_claims, start=1):
            formatted_blocks.append(f"[CLAIM {idx}] {claim}")
            
        _emit(log, f"Retrieved {len(top_claims)} FEVER claims.")
        
    else:
        evidence_text, blocks = fetch_wikipedia_evidence(query, limit=4, log=log, call_tag="A")
        if not evidence_text:
            return FALLBACK_ANSWER, "No Wikipedia evidence found (Call A)."
        formatted_blocks.append(evidence_text)

    context = "\n".join(formatted_blocks)

    # ==========================================
    # GRAPH EXTRACTION (confidence at 80% per flow diagram)
    # ==========================================
    graph_context = extract_knowledge_graph_with_confidence(
        context,
        llm,
        confidence_threshold=80,
        log=log,
    )

    ultimate_context = (
        f"WIKIPEDIA API CALL A EVIDENCE (For answer building only):\n{context}"
        f"\n\nKNOWLEDGE GRAPH FACTS (Source: extracted evidence):\n{graph_context}"
    )

    # ==========================================
    # ANSWER GENERATION
    # ==========================================
    _emit(log, "Generating answer...")
    try:
        trimmed_context = ultimate_context[:3000]

        short_prompt = f"""You are a factual assistant. Read the EVIDENCE and answer the QUERY.

RULES:
1. If the EVIDENCE contains facts about the QUERY topic, answer in 2–4 sentences using ONLY those facts. Never add outside knowledge.
2. If the EVIDENCE is empty, missing, or completely unrelated to the QUERY, reply EXACTLY:
   "{FALLBACK_ANSWER}"
3. Never refuse to answer when the evidence IS relevant — use every relevant fact you can find.

EVIDENCE:
{trimmed_context}

QUERY: {query}

ANSWER:"""

        response = llm.invoke(short_prompt)
        final_answer = _sanitize_answer(response)

        # ── RESCUE: Only retry if evidence is CLEARLY RELEVANT to the query ──
        # This prevents forcing answers for queries where evidence is unrelated
        # (e.g., FEVER claims that don't actually answer the question).
        if looks_like_refusal(final_answer) and evidence_is_relevant(query, trimmed_context):
            _emit(log, "Fallback returned despite relevant evidence — retrying...")
            rescue_prompt = f"""Based on the Wikipedia information below, answer this question.

Question: {query}

Wikipedia Information:
{trimmed_context[:2000]}

Write a direct answer in 1-3 sentences using the information above."""

            rescue_response = llm.invoke(rescue_prompt)
            rescue_answer = _sanitize_answer(rescue_response)
            if not looks_like_refusal(rescue_answer):
                final_answer = rescue_answer

    except Exception as e:
        print(f"❌ LLM generation failed: {e}")
        final_answer = FALLBACK_ANSWER

    print("\n" + "="*60)
    print("🗣️ LLM RAG RESPONSE:")
    print("="*60)
    print(final_answer)
    print("="*60)

    _emit(log, f"ANSWER: {final_answer}")
    _emit(log, f"CONTEXT LENGTH: {len(ultimate_context)}")

    return final_answer, ultimate_context


def looks_like_refusal(answer: str) -> bool:
    """Check if the answer is a refusal/fallback rather than a real answer.
    Exported (no underscore) so app.py helper check can use it."""
    text = (answer or "").strip()
    if not text:
        return True
    if text == FALLBACK_ANSWER:
        return True
    if len(text.split()) < 25:
        refusal_patterns = [
            r"\bI do not have enough information\b",
            r"\bI don'?t have enough information\b",
            r"\bcannot answer\b",
            r"\bcan'?t answer this\b",
            r"\bnot enough info(rmation)?\b",
            r"\bunable to answer\b",
            r"\bno relevant (evidence|information)\b",
            r"\bI cannot provide\b",
            r"\bI'm unable to\b",
        ]
        for pattern in refusal_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
    return False


if __name__ == "__main__":
    test_query = "Who is Draupadi Murmu"
    generate_rag_answer(test_query, test_type="General")