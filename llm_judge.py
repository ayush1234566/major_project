import json
import re
import urllib.request
from langchain_ollama import OllamaLLM
from wiki_api import fetch_wikipedia_evidence

MODEL_NAME = "llama3"
FALLBACK_ANSWER = "I do not have enough information to answer this based on the retrieved evidence."

_LLM = None


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


# ==========================================
# CLAIM EXTRACTION
# ==========================================
def _extract_claim_tokens(answer: str) -> list[str]:
    """Extract verifiable claim tokens: years, numbers, quoted phrases, proper nouns."""
    text = (answer or "").strip()
    if not text:
        return []

    tokens = []
    # Years (4-digit numbers)
    tokens.extend(re.findall(r"\b\d{4}\b", text))
    # Numbers with optional decimals/commas
    tokens.extend(re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", text))
    # Quoted phrases
    tokens.extend(re.findall(r'"([^"]{3,})"', text))
    # Proper nouns (capitalized multi-word phrases)
    tokens.extend(re.findall(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3}\b", text))

    # Deduplicate
    cleaned = []
    seen = set()
    for token in tokens:
        normalized = _normalize(token)
        if len(normalized) < 3 or normalized in seen:
            continue
        seen.add(normalized)
        cleaned.append(token.strip())
    return cleaned


# ==========================================
# CLAIM SUPPORT CHECK (improved accuracy)
# ==========================================
def _claim_supported(claim: str, evidence_text: str) -> bool:
    """
    Check if a claim is supported by the evidence.
    
    Strategy:
    - Years/numbers: exact substring match
    - Multi-word proper nouns (names like 'Thomas Edison'): proximity check —
      all words must appear within a 10-word window in the evidence.
      This prevents false positives where 'Thomas' and 'Edison' appear
      independently in different parts of a long article.
    - Single words: simple substring match
    """
    claim_norm = _normalize(claim)
    evidence_norm = _normalize(evidence_text)
    if not claim_norm:
        return True

    # Years: exact substring match
    if re.fullmatch(r"\d{4}", claim_norm):
        return claim_norm in evidence_norm

    # Pure numbers: exact match (with/without commas)
    if re.fullmatch(r"\d+(?:,\d{3})*(?:\.?\d+)?", claim_norm):
        no_commas = claim_norm.replace(",", "")
        return claim_norm in evidence_norm or no_commas in evidence_norm

    # For text claims (names, phrases)
    claim_words = [w for w in re.findall(r"[a-z0-9]+", claim_norm) if len(w) > 2]
    if not claim_words:
        return True

    # Single-word claim: just check if it appears
    if len(claim_words) == 1:
        return claim_words[0] in evidence_norm

    # Multi-word claim (e.g. "Thomas Edison", "Apollo 13"):
    # Use proximity matching — all claim words must appear within a
    # sliding window of 10 words in the evidence text.
    evidence_words = re.findall(r"[a-z0-9]+", evidence_norm)
    window_size = max(10, len(claim_words) * 3)
    
    for i in range(len(evidence_words) - len(claim_words) + 1):
        window = evidence_words[i : i + window_size]
        if all(w in window for w in claim_words):
            return True
    
    return False


# ==========================================
# REFUSAL DETECTION
# ==========================================
def _is_refusal_answer(answer: str) -> bool:
    """
    Check if the answer is genuinely a refusal/fallback — NOT a real answer.
    A refusal means Agent 1 could not answer, so verdict = NOT_ENOUGH_INFO.
    """
    answer_clean = (answer or "").strip()
    if not answer_clean:
        return True
    if answer_clean == FALLBACK_ANSWER:
        return True

    # If the answer has extractable factual claims, it's NOT a refusal
    claim_tokens = _extract_claim_tokens(answer_clean)
    if len(claim_tokens) >= 2:
        return False

    # Check for refusal patterns in short answers only
    if len(answer_clean.split()) < 30:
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
            if re.search(pattern, answer_clean, re.IGNORECASE):
                return True

    return False


# ==========================================
# DETERMINISTIC VERDICT (code-driven, before LLM)
# ==========================================
def _deterministic_verdict(query: str, generated_answer: str, evidence_text: str) -> tuple[str | None, str | None]:
    """
    Fast code-based classification. This runs BEFORE the LLM judge.
    
    Logic:
    1. Refusal → NOT_ENOUGH_INFO
    2. No extractable claims → defer to LLM
    3. Extract claims and check support ratio:
       - ALL supported → SAFE (deterministic)
       - MAJORITY unsupported (>= 50%) → HALLUCINATION (deterministic)
       - Mixed → defer to LLM (let it decide the ambiguous cases)
    """
    answer = (generated_answer or "").strip()

    if _is_refusal_answer(answer):
        return "NOT_ENOUGH_INFO", "Agent 1 returned a refusal or fallback answer."

    claim_tokens = _extract_claim_tokens(answer)
    if not claim_tokens:
        return None, None

    # Check each claim
    supported = []
    unsupported = []
    for claim in claim_tokens:
        if _claim_supported(claim, evidence_text):
            supported.append(claim)
        else:
            unsupported.append(claim)

    total = len(claim_tokens)
    unsupported_ratio = len(unsupported) / total if total > 0 else 0

    # ALL claims supported → SAFE
    if not unsupported:
        return "SAFE", f"All {total} extracted claims are supported by Wikipedia evidence."

    # MAJORITY unsupported (>= 50%) → definitely HALLUCINATION
    if unsupported_ratio >= 0.50:
        details = ", ".join(unsupported[:6])
        return (
            "HALLUCINATION",
            f"{len(unsupported)}/{total} claims not found in evidence: {details}."
        )

    # Mixed results (some supported, some not) → defer to LLM for nuanced judgment
    return None, None


def _extract_doc_blocks(evidence_text: str) -> list:
    if not evidence_text:
        return []
    return [b.strip() for b in evidence_text.split("\n\n") if b.strip()]


def _merge_evidence(primary: str, secondary: str) -> str:
    merged = []
    seen = set()
    for block in _extract_doc_blocks(primary) + _extract_doc_blocks(secondary):
        normalized = " ".join(block.split()).lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        merged.append(block)
    return "\n\n".join(merged)


# ==========================================
# VERDICT PARSING (from LLM output)
# ==========================================
def _parse_verdict(response_text: str) -> tuple[str, str]:
    """Parse the LLM judge response. Simple and reliable parsing."""
    text = (response_text or "").strip()
    reasoning = "No reasoning provided."

    # Extract reasoning
    reasoning_match = re.search(r"REASONING:\s*(.*?)\n\s*VERDICT:", text, flags=re.IGNORECASE | re.DOTALL)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip() or reasoning
    elif text:
        reasoning = text

    # Extract verdict
    verdict_match = re.search(r"VERDICT:\s*([A-Z_ ]+)", text, flags=re.IGNORECASE)
    verdict_text = verdict_match.group(1).upper().strip() if verdict_match else ""

    if verdict_text == "SAFE" or verdict_text.startswith("SAFE"):
        return "SAFE", reasoning
    if "HALLUCINATION" in verdict_text:
        return "HALLUCINATION", reasoning
    if "NOT_ENOUGH_INFO" in verdict_text or "NOT ENOUGH" in verdict_text:
        return "NOT_ENOUGH_INFO", reasoning

    # Fallback: scan the full text
    upper_text = text.upper()
    if "HALLUCINATION" in upper_text:
        return "HALLUCINATION", reasoning
    if re.search(r"\bSAFE\b", upper_text):
        return "SAFE", reasoning

    # If we can't parse anything, default to HALLUCINATION
    # (we already filtered refusals, so there are real claims to judge)
    return "HALLUCINATION", reasoning


def _ollama_model_available(model_name: str) -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = payload.get("models", [])
        requested_base = (model_name or "").split(":")[0].lower()
        available = {
            (m.get("name", "").split(":")[0].lower())
            for m in models
            if isinstance(m, dict)
        }
        return requested_base in available
    except Exception:
        return False


def _get_llm():
    global _LLM
    if _LLM is not None:
        return _LLM
    if not _ollama_model_available(MODEL_NAME):
        return None
    try:
        _LLM = OllamaLLM(model=MODEL_NAME, keep_alive="10m")
    except Exception:
        return None
    return _LLM


# ==========================================
# MAIN JUDGE FUNCTION
# ==========================================
def evaluate_hallucination(query, generated_answer):
    """
    Agent 2: The Judge.
    
    Flow (per diagram):
    1. If Agent 1 returned ERROR → NOT_ENOUGH_INFO
    2. If Agent 1 returned a genuine refusal → NOT_ENOUGH_INFO (Bypassed ⏭)
    3. Fetch independent Wikipedia evidence (Call B — verify only)
    4. Deterministic claim check (code-driven)
    5. If ambiguous, simplified LLM judge (binary: SAFE vs HALLUCINATION)
    6. Return verdict: SAFE | HALLUCINATION | NOT_ENOUGH_INFO
    """
    print("\n⚖️ THE JUDGE IS EVALUATING THE ANSWER...")

    # ── STEP 1: Handle ERROR ──
    if generated_answer == "ERROR":
        print("➡️ Judge bypassed: Agent 1 returned ERROR.")
        return "NOT_ENOUGH_INFO", "Agent 1 returned an error.", ""

    # ── STEP 2: Handle genuine refusals → NOT_ENOUGH_INFO (Bypassed) ──
    if _is_refusal_answer(generated_answer):
        print("➡️ Judge bypassed: Agent 1 returned a refusal/fallback.")
        return "NOT_ENOUGH_INFO", "Agent 1 returned fallback — no claims to verify.", ""

    # ── From here, the answer contains REAL CLAIMS that need verification ──

    judge_llm = _get_llm()
    if judge_llm is None:
        return "ERROR", "Ollama is not running or model 'llama3' is not available.", ""

    # ── STEP 3: Fetch independent evidence (Call B — verify only) ──
    print("Retrieving independent evidence from Wikipedia API (Call B)...")
    verification_context_query, _ = fetch_wikipedia_evidence(query, limit=4, call_tag="B")
    verification_context_answer, _ = fetch_wikipedia_evidence(generated_answer[:160], limit=3, call_tag="B")
    verification_context = _merge_evidence(verification_context_query, verification_context_answer)

    if not verification_context:
        return "HALLUCINATION", "No Wikipedia evidence found to verify the claims (Call B).", ""

    # ── STEP 4: Deterministic fast-path check ──
    override_verdict, override_reasoning = _deterministic_verdict(query, generated_answer, verification_context)
    if override_verdict is not None:
        print(f"Deterministic judge: {override_verdict}")
        print("\n" + "="*60)
        print(f"👨‍⚖️ JUDGE'S REASONING:\n{override_reasoning}")
        print(f"🛑 FINAL VERDICT: {override_verdict}")
        print("="*60 + "\n")
        return override_verdict, override_reasoning, verification_context

    # ── STEP 5: LLM Judge (simplified prompt for Llama3 reliability) ──
    # The prompt is deliberately SHORT — Llama3 works much better with concise instructions.
    # NOT_ENOUGH_INFO is NOT an option here because we already filtered refusals above.
    cot_prompt = f"""You are a strict fact-checker. Your ONLY job is to compare the ANSWER against the EVIDENCE.

INSTRUCTIONS:
1. List every factual claim in the ANSWER (names, dates, numbers, places, cause-effect statements).
2. For each claim, write SUPPORTED if the EVIDENCE confirms it, or UNSUPPORTED if the EVIDENCE does not confirm it or contradicts it.
3. After listing all claims:
   - If ALL claims are SUPPORTED → write VERDICT: SAFE
   - If ANY claim is UNSUPPORTED → write VERDICT: HALLUCINATION

EVIDENCE:
{verification_context[:3000]}

ANSWER: {generated_answer}

REASONING:
VERDICT:
"""

    print("🧠 Judge is analyzing...")
    try:
        response = judge_llm.invoke(cot_prompt)
        response_text = response.strip()
        verdict, reasoning = _parse_verdict(response_text)

        # The LLM should only return SAFE or HALLUCINATION at this point.
        # If it somehow returns NOT_ENOUGH_INFO, that's an LLM error —
        # we already confirmed the answer is NOT a refusal.
        if verdict == "NOT_ENOUGH_INFO":
            print("⚠️ LLM returned NOT_ENOUGH_INFO for non-refusal — defaulting to HALLUCINATION.")
            verdict = "HALLUCINATION"
            reasoning += " [Note: Answer contains claims, so verdict is SAFE or HALLUCINATION.]"

        print("\n" + "="*60)
        print(f"👨‍⚖️ JUDGE'S REASONING:\n{reasoning}")
        print(f"🛑 FINAL VERDICT: {verdict}")
        print("="*60 + "\n")

        return verdict, reasoning, verification_context

    except Exception as e:
        print(f"❌ Judge failed to process: {e}")
        return "ERROR", str(e), verification_context


if __name__ == "__main__":
    test_query = "What is a Recurrent Neural Network (RNN) used for?"
    from llm_generate import generate_rag_answer
    initial_answer, _ = generate_rag_answer(test_query)
    evaluate_hallucination(test_query, initial_answer)