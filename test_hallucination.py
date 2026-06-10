import sys
from llm_judge import evaluate_hallucination

query = "What is the speed of light in metres per second?"
generated_answer = "The speed of light in a vacuum is 100 metres per second."

print("Query:", query)
print("Answer:", generated_answer)

verdict, reasoning, context = evaluate_hallucination(query, generated_answer)
print("Verdict:", verdict)
print("Reasoning:", reasoning)
print("Context:", context[:200] + "...")
