from langchain_ollama import OllamaLLM

print("\n--- 🤖 TESTING AI ENGINE CONNECTION ---")
print("Attempting to wake up Ollama...")

try:
    # IMPORTANT: If you are using a different model like 'mistral' or 'phi3', 
    # change "llama3" below to match your exact model name!
    model_name = "llama3" 
    
    llm = OllamaLLM(model=model_name)
    
    print(f"Sending a test message to {model_name}...")
    response = llm.invoke("Please say the word 'SUCCESS' and nothing else.")
    
    print(f"\n✅ ENGINE IS WORKING! The AI replied: {response}\n")

except Exception as e:
    print(f"\n❌ FATAL ERROR: The AI Engine crashed. Here is exactly why:")
    print(str(e))
    print("\n------------------------------------------------------\n")