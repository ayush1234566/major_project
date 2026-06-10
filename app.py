import warnings
warnings.filterwarnings("ignore")
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import re
import streamlit as st
from llm_generate import generate_rag_answer, evidence_is_relevant, looks_like_refusal
from llm_judge import evaluate_hallucination
from self_correct import self_correct_answer

FALLBACK_ANSWER = "I do not have enough information to answer this based on the retrieved evidence."


# ==========================================
# HELPER CHECK — Evidence-Emptiness Guard
# ==========================================
def _is_personal_query(query: str) -> bool:
    """
    Detect queries that are fundamentally unanswerable by Wikipedia.
    E.g. 'What did I eat for breakfast today?' — personal, time-specific.
    """
    q_lower = (query or "").lower()
    personal_pronouns = re.findall(r"\b(i|my|me|mine|you|your|we|our)\b", q_lower)
    # Also check for time words that make it ephemeral
    time_words = re.findall(r"\b(today|yesterday|tonight|last night|this morning|right now|currently)\b", q_lower)
    # Has proper nouns? If yes, it might be a real factual question phrased personally
    proper_nouns = re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", query or "")
    # Filter out sentence-start capitals (first word)
    words = (query or "").split()
    if words and proper_nouns and proper_nouns[0] == words[0]:
        proper_nouns = proper_nouns[1:]
    
    # Personal + time-specific + no proper nouns = unanswerable
    if personal_pronouns and time_words and not proper_nouns:
        return True
    # Strongly personal with no factual anchors
    if len(personal_pronouns) >= 2 and not proper_nouns:
        return True
    return False


def helper_evidence_check(query: str, initial_answer: str, generation_context: str) -> str:
    """
    Helper check between Agent 1 and Agent 2.
    
    Inspects the generation context to decide the fastest correct path:
    
    Returns:
      - "EMPTY_EVIDENCE"  → evidence is genuinely empty or unrelated to the query.
                            Skip judge entirely → NOT_ENOUGH_INFO immediately (no LLM call wasted).
      - "WRONG_REFUSAL"   → Agent 1 returned a fallback/refusal but the evidence IS relevant.
                            Force judge to evaluate → will produce a correct verdict.
      - "PROCEED"         → Agent 1 gave a real answer with real evidence. Normal judge flow.
    """
    is_refusal = looks_like_refusal(initial_answer)
    
    # ── Fast path: personal/unanswerable queries ──
    # Wikipedia can never answer these regardless of what Agent 1 returned
    if _is_personal_query(query):
        return "EMPTY_EVIDENCE"
    
    # Strip the framing text to get just the raw Wikipedia evidence
    raw_evidence = generation_context or ""
    # Remove knowledge graph section — only check Wikipedia evidence
    wiki_part = raw_evidence.split("KNOWLEDGE GRAPH FACTS")[0] if "KNOWLEDGE GRAPH FACTS" in raw_evidence else raw_evidence
    # Remove the header label
    wiki_part = wiki_part.replace("WIKIPEDIA API CALL A EVIDENCE (For answer building only):", "").strip()
    
    has_evidence = len(wiki_part.strip()) > 50
    evidence_relevant = evidence_is_relevant(query, wiki_part) if has_evidence else False
    
    # Case 1: Evidence is genuinely empty or completely unrelated
    if not has_evidence or not evidence_relevant:
        if is_refusal:
            # Agent 1 correctly refused — confirm with NOT_ENOUGH_INFO immediately
            return "EMPTY_EVIDENCE"
        else:
            # Agent 1 answered despite no relevant evidence — let judge check
            return "PROCEED"
    
    # Case 2: Evidence IS relevant but Agent 1 wrongly refused
    if is_refusal and evidence_relevant:
        return "WRONG_REFUSAL"
    
    # Case 3: Normal — real answer with relevant evidence
    return "PROCEED"


# --- UI Setup ---
st.set_page_config(page_title="Universal Fact-Checker", page_icon="🔍", layout="centered")

st.title("🔍 Universal Anti-Hallucination Engine")
st.markdown("Ask a question and the pipeline will generate an answer from Wikipedia, judge it for hallucinations, and self-correct if necessary.")

# --- User Input ---
if "user_query" not in st.session_state:
    st.session_state.user_query = ""

query = st.text_input(
    "Enter your question:",
    placeholder="e.g., Who is the current Prime Minister of India?",
    key="user_query"
)

if st.button("Generate & Verify"):
    if not query:
        st.warning("Please enter a question first.")
    else:
        # ── STEP 1: GENERATION ──────────────────────────────────────────
        st.write("---")
        status = st.status("Live pipeline log", expanded=True)

        def log_line(message: str) -> None:
            status.write(message)

        with st.spinner("🤖 Agent 1: Searching Wikipedia API (Call A) and generating an answer using Llama3..."):
            initial_answer, generation_context = generate_rag_answer(query, log=log_line)

        if initial_answer == "ERROR":
            status.update(label="Generation failed", state="error")
            st.error("Agent 1 failed to generate an answer. Check Ollama and your internet connection.")
            st.stop()

        status.update(label="Generation complete", state="complete")

        st.subheader("📝 Initial Generated Answer")
        st.info(initial_answer)

        with st.expander("📄 View Retrieved Evidence (Wikipedia API Call A + Knowledge Graph)"):
            st.write(generation_context)

        # ✅ Knowledge Graph Confidence Visualisation
        st.subheader("🕸️ Knowledge Graph Confidence Scores")
        lines = generation_context.split("\n")
        trusted_lines = [l for l in lines if "TRUSTED GRAPH FACT" in l]

        if trusted_lines:
            for line in trusted_lines:
                score_match = re.search(r"Score:\s*(\d+)", line)
                fact_match  = re.search(r"\):\s*(.+)$", line)
                if score_match and fact_match:
                    score = int(score_match.group(1))
                    fact  = fact_match.group(1).strip()[:80]
                    color = "normal" if score >= 90 else "off"
                    st.progress(
                        score / 100,
                        text=f"{score}%  —  {fact}"
                    )
        else:
            st.caption("No Knowledge Graph facts were extracted for this query.")

        # ── HELPER CHECK — Evidence-Emptiness Guard ─────────────────────
        st.write("---")
        helper_result = helper_evidence_check(query, initial_answer, generation_context)

        if helper_result == "EMPTY_EVIDENCE":
            # ✅ Fast path: genuinely no relevant evidence → NOT_ENOUGH_INFO immediately
            # No LLM judge call wasted — pure code decision.
            st.subheader("🛡️ Helper Check")
            st.info("Evidence is empty or unrelated to the query — skipping Judge (no LLM call wasted).")

            st.subheader("⚖️ Judge Verdict")
            st.info("**Status:** BYPASSED ⏭️")
            st.write("**Reasoning:** Helper confirmed evidence is genuinely empty or unrelated — NOT_ENOUGH_INFO.")
            st.subheader("🧯 Fallback Answer")
            st.info(FALLBACK_ANSWER)

            judge_verdict = "NOT_ENOUGH_INFO"
            judge_reasoning = "Helper confirmed evidence is genuinely empty or unrelated."
            judge_evidence = ""

        else:
            if helper_result == "WRONG_REFUSAL":
                # Agent 1 wrongly refused but evidence is relevant — force judge
                st.subheader("🛡️ Helper Check")
                st.warning("Agent 1 refused but evidence IS relevant — forcing Judge to evaluate.")

            # ── STEP 2: JUDGING ─────────────────────────────────────────
            with st.spinner("⚖️ Agent 2: Verifying against Wikipedia API (Call B)..."):
                judge_verdict, judge_reasoning, judge_evidence = evaluate_hallucination(
                    query, initial_answer
                )

            st.subheader("⚖️ Judge Verdict")

            if judge_verdict == "ERROR":
                st.error("Judge could not run. Check Ollama and model availability.")
                st.write(f"**Reasoning:** {judge_reasoning}")

            elif judge_verdict == "SAFE":
                st.success(f"**Status:** {judge_verdict} ✅")
                st.write(f"**Reasoning:** {judge_reasoning}")
                st.subheader("✅ Final Answer")
                st.success(initial_answer)
                st.balloons()

            elif judge_verdict == "HALLUCINATION":
                st.error(f"**Status:** {judge_verdict} ❌")
                st.write(f"**Reasoning:** {judge_reasoning}")

                # ── STEP 3: SELF-CORRECTION ─────────────────────────────
                with st.spinner("🔄 Agent 3: Correcting Hallucination..."):
                    corrected_answer = self_correct_answer(
                        query, judge_evidence, initial_answer, judge_reasoning
                    )

                st.subheader("🎯 Final Corrected Answer")
                if corrected_answer.startswith("ERROR"):
                    st.error(corrected_answer)
                else:
                    st.success(corrected_answer)

            elif judge_verdict == "NOT_ENOUGH_INFO":
                st.info("**Status:** BYPASSED ⏭️")
                st.write(f"**Reasoning:** {judge_reasoning}")
                st.subheader("🧯 Fallback Answer")
                st.info(FALLBACK_ANSWER)

            else:
                st.warning(f"**Status:** {judge_verdict} ⚠️")
                st.write(f"**Reasoning:** {judge_reasoning}")

        with st.expander("📄 View Judge Evidence (Wikipedia API Call B)"):
            if judge_evidence:
                st.write(judge_evidence)
            else:
                st.caption("No Wikipedia evidence was retrieved for this query.")

        # ✅ Evidence Provenance Panel (shown after every run)
        st.write("---")
        st.subheader("🗂️ Evidence Provenance")
        st.caption("Shows which source each agent used and why — so the pipeline is fully auditable.")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**📋 Wikipedia API (Call A)**")
            st.caption(
                "Used by Agent 1 (Generator) only. "
                "Retrieves Wikipedia summaries to build the initial answer."
            )
            st.markdown(
                "<span style='color:green; font-size:12px'>● Generation source</span>",
                unsafe_allow_html=True
            )

        with col2:
            st.markdown("**📚 Wikipedia API (Call B)**")
            st.caption(
                "Used by Agent 2 (Judge) only. "
                "Verifies the answer against independent Wikipedia evidence."
            )
            st.markdown(
                "<span style='color:orange; font-size:12px'>● Verification source</span>",
                unsafe_allow_html=True
            )

        with col3:
            st.markdown("**✍️ Wikipedia API (Call B)**")
            st.caption(
                "Used by Agent 3 (Self-Corrector) only. "
                "Rewrites the answer using the same independent evidence."
            )
            st.markdown(
                "<span style='color:blue; font-size:12px'>● Verification + Benchmark source</span>",
                unsafe_allow_html=True
            )