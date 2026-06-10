import json
import re
import urllib.request
from langchain_ollama import OllamaLLM

MODEL_NAME = "llama3"
_LLM = None
FALLBACK_ANSWER = "I do not have enough information to answer this based on the retrieved evidence."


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


def _sanitize_answer(raw_text: str) -> str:
    text = (raw_text or "").strip()
    text = text.replace("```", " ").replace('"""', " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else FALLBACK_ANSWER


def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _looks_like_refusal(answer: str) -> bool:
    """Check if the corrected answer is a refusal rather than a real fix."""
    text = (answer or "").strip()
    if not text or text == FALLBACK_ANSWER:
        return True
    if len(text.split()) < 25:
        refusal_patterns = [
            r"\bI do not have enough information\b",
            r"\bI don'?t have enough information\b",
            r"\bcannot answer\b",
            r"\bnot enough info\b",
            r"\bunable to answer\b",
        ]
        for pattern in refusal_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
    return False


def _filter_evidence(evidence_context: str, query: str, max_blocks: int = 4) -> str:
    blocks = [b.strip() for b in (evidence_context or "").split("\n\n") if b.strip()]
    if not blocks:
        return ""
    query_tokens = _tokenize(query)
    scored = []
    for block in blocks:
        overlap = len(query_tokens & _tokenize(block))
        scored.append((overlap, block))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_blocks = [b for score, b in scored[:max_blocks] if score > 0]
    if not top_blocks:
        top_blocks = blocks[:max_blocks]
    return "\n\n".join(top_blocks)


def self_correct_answer(query, evidence_context, initial_answer, judge_reasoning):
    """
    Agent 3: Self-Correction.

    Flow (per diagram):
    1. Receives query + Call B evidence + judge's critique
    2. Generates a FRESH answer from Call B evidence only
    3. Does NOT see the bad initial answer (prevents copying)
    4. Returns corrected answer grounded in Call B evidence only
    """
    print("\n🔄 Agent 3: Initiating Self-Correction...")
    print(f"Critique received from Judge: {judge_reasoning}")

    filtered_evidence = _filter_evidence(evidence_context, query)
    if not filtered_evidence:
        return FALLBACK_ANSWER

    llm = _get_llm()
    if llm is None:
        print("❌ Ollama is not running or model 'llama3' is not available.")
        return "ERROR: Self-Correction failed due to model connection."

    # ── CORRECTION PROMPT ──
    # CRITICAL: We do NOT include the initial_answer in this prompt.
    # If Llama3 sees the bad answer, it just copies it.
    # Instead, we generate a FRESH answer from the evidence + critique.
    correction_prompt = f"""You must answer the QUESTION using the WIKIPEDIA EVIDENCE below.

QUESTION: {query}

WIKIPEDIA EVIDENCE:
{filtered_evidence}

RULES:
1. Read EVERY paragraph of the evidence before answering.
2. Write a NEW, CORRECT answer in 2–4 sentences using ONLY facts from the WIKIPEDIA EVIDENCE above.
3. A previous answer was WRONG because: {judge_reasoning}
   Make sure your answer avoids those same mistakes.
4. Do NOT copy or rephrase the previous answer.
5. Do NOT refuse — the evidence contains the information you need. Find it and use it.

CORRECTED ANSWER:"""

    print("🤖 Generating Corrected Answer...")
    try:
        response = llm.invoke(correction_prompt)
        final_corrected_answer = _sanitize_answer(response)

        # ── RETRY: If the corrector returned a refusal despite having evidence ──
        if _looks_like_refusal(final_corrected_answer) and len(filtered_evidence.strip()) > 100:
            print("⚠️ Corrector returned refusal — retrying with simpler prompt...")
            retry_prompt = f"""Read ALL the information below carefully, then answer the question in 2–4 sentences.

Question: {query}

Information:
{filtered_evidence[:2000]}

Do NOT refuse. Use the facts from the information above.

Answer:"""

            retry_response = llm.invoke(retry_prompt)
            retry_answer = _sanitize_answer(retry_response)
            if not _looks_like_refusal(retry_answer):
                final_corrected_answer = retry_answer

        print("\n" + "="*60)
        print("🎯 AGENT 3 FINAL CORRECTED ANSWER:")
        print("="*60)
        print(final_corrected_answer)
        print("="*60 + "\n")

        return final_corrected_answer

    except Exception as e:
        print(f"❌ Correction generation failed: {e}")
        return FALLBACK_ANSWER