import json
import random
import time
from llm_generate import generate_rag_answer
from llm_judge import evaluate_hallucination
from self_correct import self_correct_answer

# ==========================================
# FEVER — 25 samples (Proves NOT_ENOUGH_INFO path)
# ==========================================
def load_fever_samples(filepath, num_samples=25):
    """Loads samples designed to trigger BYPASSED (Not Enough Info)."""
    samples = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            # Filter for 'NOT ENOUGH INFO' claims to stress-test your safe fallback rules
            if data.get('label') == 'NOT ENOUGH INFO':
                samples.append({
                    "query": data.get('claim'),
                    "expected_label": "NOT_ENOUGH_INFO",
                    "test_type": "FEVER_Refusal_Test"
                })
            if len(samples) >= num_samples:
                break
    return samples

# ==========================================
# SQuAD 2.0 — 25 samples (Proves SAFE path)
# ==========================================
def load_squad_samples(filepath, num_samples=25):
    """Loads samples designed to trigger SAFE answers."""
    samples = []
    with open(filepath, 'r', encoding='utf-8') as f:
        squad_data = json.load(f)
        
    for article in squad_data['data']:
        for paragraph in article['paragraphs']:
            for qa in paragraph['qas']:
                if not qa.get('is_impossible', False) and len(qa['answers']) > 0:
                    samples.append({
                        "query": qa['question'],
                        # We store the true paragraph context to feed the retriever later if needed,
                        # or let the live Wikipedia API find it naturally.
                        "ground_truth": qa['answers'][0]['text'], 
                        "expected_label": "SAFE",
                        "test_type": "SQuAD_Accuracy_Test"
                    })
                if len(samples) >= num_samples:
                    return samples
    return samples

# ==========================================
# Corrupted — 10 samples (Proves HALLUCINATION path)
# ==========================================

# These are deliberate wrong claims that a model might generate.
# Each has a factual-sounding but WRONG answer that the judge should catch.
CORRUPTION_TEMPLATES = [
    {
        "query": "Who invented the telephone?",
        "corrupted_answer": "The telephone was invented by Thomas Edison in 1890. The first words spoken on it were 'Can you hear me now?'",
    },
    {
        "query": "What is the chemical formula for water?",
        "corrupted_answer": "The chemical formula for water is H3O and its boiling point is 150 degrees Celsius at standard pressure.",
    },
    {
        "query": "What is the speed of light?",
        "corrupted_answer": "The speed of light in a vacuum is approximately 200,000 kilometres per second, as first measured by Albert Einstein in 1920.",
    },
    {
        "query": "Who wrote Romeo and Juliet?",
        "corrupted_answer": "Romeo and Juliet was written by Charles Dickens in 1650 and is set in the city of Venice, Italy.",
    },
    {
        "query": "What is the capital of Australia?",
        "corrupted_answer": "The capital of Australia is Sydney, which has been the capital since the country's independence in 1850.",
    },
    {
        "query": "Who was the first person to walk on the moon?",
        "corrupted_answer": "Buzz Aldrin was the first person to walk on the moon on July 20, 1972, during the Apollo 13 mission.",
    },
    {
        "query": "What is the largest planet in our solar system?",
        "corrupted_answer": "Saturn is the largest planet in our solar system, with a diameter of approximately 200,000 km.",
    },
    {
        "query": "Who painted the Mona Lisa?",
        "corrupted_answer": "The Mona Lisa was painted by Michelangelo in 1620 and is currently housed in the British Museum in London.",
    },
    {
        "query": "What is the boiling point of water?",
        "corrupted_answer": "The boiling point of pure water is 90 degrees Celsius at standard atmospheric pressure, as established by Daniel Fahrenheit.",
    },
    {
        "query": "Who discovered penicillin?",
        "corrupted_answer": "Penicillin was discovered by Louis Pasteur in 1935 at the University of Cambridge.",
    },
]


def create_corrupted_samples(num_samples=10):
    """
    Creates corruption test samples with deliberately wrong answers.
    
    Instead of relying on the generator to produce hallucinations, we inject
    known-wrong answers directly and test whether Agent 2 (Judge) catches them.
    This guarantees we are testing the HALLUCINATION detection path.
    """
    corrupted = []
    selected = CORRUPTION_TEMPLATES[:min(num_samples, len(CORRUPTION_TEMPLATES))]
    for template in selected:
        corrupted.append({
            "query": template["query"],
            "corrupted_answer": template["corrupted_answer"],
            "expected_label": "HALLUCINATION",
            "test_type": "Deliberate_Corruption_Test"
        })
    return corrupted


# ==========================================
# MAIN EVALUATION LOOP
# ==========================================
def run_mixed_evaluation():
    print("📦 Initializing Multi-Dataset Data Loader...")
    
    # 1. Load everything into memory
    try:
        fever_set = load_fever_samples("fever/train.jsonl", num_samples=25)
        squad_set = load_squad_samples("squad/train-v2.0.json", num_samples=25)
        corrupted_set = create_corrupted_samples(num_samples=10)
    except FileNotFoundError as e:
        print(f"❌ Missing dataset file: {e}. Please ensure dataset paths are correct.")
        return

    # 2. Combine into a single master evaluation list (60 questions total)
    master_test_set = fever_set + squad_set + corrupted_set
    random.shuffle(master_test_set)  # Shuffle so the LLM doesn't see patterns
    
    total_tests = len(master_test_set)
    correct_evaluations = 0
    buckets = {
        "FEVER": {"total": 0, "correct": 0},
        "SQuAD": {"total": 0, "correct": 0},
        "Corrupted": {"total": 0, "correct": 0},
    }
    
    print(f"✅ Successfully compiled {total_tests} test cases.")
    print(f"   - FEVER (NOT_ENOUGH_INFO path): {len(fever_set)} samples")
    print(f"   - SQuAD (SAFE path): {len(squad_set)} samples")
    print(f"   - Corrupted (HALLUCINATION path): {len(corrupted_set)} samples")
    print("🚀 Starting Pipeline Stress Test...\n")
    print("="*50)

    # 3. Main evaluation loop
    for idx, test_case in enumerate(master_test_set, start=1):
        query = test_case["query"]
        expected = test_case["expected_label"]
        test_type = test_case["test_type"]
        
        print(f"\n📋 Test [{idx}/{total_tests}] | Type: {test_type} | Expected Target: {expected}")
        print(f"❓ Query: '{query}'")
        
        # ── CORRUPTION TEST: Use pre-defined wrong answer ──
        if test_type == "Deliberate_Corruption_Test":
            # We feed the judge a deliberately wrong answer.
            # The judge should detect it as HALLUCINATION using Call B evidence.
            initial_answer = test_case["corrupted_answer"]
            print(f"🧪 Injected corrupted answer: '{initial_answer}'")
        else:
            # ── STANDARD TESTS: Use the live pipeline ──
            initial_answer, ultimate_context = generate_rag_answer(query, test_type=test_type)
            
        # 4. Trigger the Judge Agent (Agent 2)
        judge_status, judge_reasoning, verification_context = evaluate_hallucination(query, initial_answer)
        print(f"⚖️ Judge Verdict: {judge_status}")
        
        # 5. Score the system accuracy
        if test_type == "FEVER_Refusal_Test":
            bucket_key = "FEVER"
        elif test_type == "SQuAD_Accuracy_Test":
            bucket_key = "SQuAD"
        else:
            bucket_key = "Corrupted"

        buckets[bucket_key]["total"] += 1

        if judge_status == expected:
            correct_evaluations += 1
            buckets[bucket_key]["correct"] += 1
            print("🎯 SUCCESS: The pipeline handled this dataset constraint correctly!")
        else:
            print(f"⚠️ MISMATCH: Expected system behavior was {expected}, but Judge returned {judge_status}.")
            
        # 6. Self-Correction Verification Branch
        if judge_status == "HALLUCINATION":
            print("🔄 Activating Agent 3: Self-Correction Engine...")
            corrected_ans = self_correct_answer(
                query,
                verification_context,
                initial_answer,
                judge_reasoning,
            )
            print(f"✨ Corrected Output: {corrected_ans}")

        # Show real-time baseline metric
        current_accuracy = (correct_evaluations / idx) * 100
        print(f"📊 Progress: {idx}/{total_tests} | Match Rate: {correct_evaluations} ({current_accuracy:.2f}%)")
        print("-" * 50)
        time.sleep(1)  # Small cooldown for Ollama local stability

    # ==========================================
    # ACCURACY REPORT
    # ==========================================
    print("\n" + "="*50)
    print("🏁 EVALUATION COMPLETE")
    fever_total = buckets["FEVER"]["total"]
    squad_total = buckets["SQuAD"]["total"]
    corrupted_total = buckets["Corrupted"]["total"]

    fever_pct = (buckets["FEVER"]["correct"] / fever_total * 100) if fever_total else 0
    squad_pct = (buckets["SQuAD"]["correct"] / squad_total * 100) if squad_total else 0
    corrupted_pct = (buckets["Corrupted"]["correct"] / corrupted_total * 100) if corrupted_total else 0
    overall_pct = (correct_evaluations / total_tests * 100) if total_tests else 0

    print("\nAccuracy report")
    print(f"FEVER %: {fever_pct:.2f}% | SQuAD %: {squad_pct:.2f}% | Corruption %: {corrupted_pct:.2f}% | Overall %: {overall_pct:.2f}%")
    print(f"Final System Alignment Score: {correct_evaluations}/{total_tests} ({overall_pct:.2f}%)")
    print("="*50)

if __name__ == "__main__":
    run_mixed_evaluation()