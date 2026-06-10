import pickle
import os

def calculate_confidence_and_filter(query, evidence_text):
    print("\nInitializing  Confidence Scoring & Filtering...\n")
    
    # Paths to the model trained in Step 4
    vectorizer_path = "data/tfidf_vectorizer.pkl"
    model_path = "data/ml_verifier_model.pkl"
    
    if not os.path.exists(vectorizer_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Missing model files. Please ensure Step 4 ran successfully.")

    # 1. Load the Model & Vectorizer (Agent 1)
    print(" Loading Fast ML Verifier...")
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # 2. Format the input text exactly how the model was trained
    text_features = f"Evidence: {evidence_text} Claim: {query}"
    X = vectorizer.transform([text_features])

    # ---------------------------------------------------------
    # STEP 5: CONFIDENCE SCORING
    # ---------------------------------------------------------
    # .predict_proba() gives us the mathematical certainty of the model
    probs = model.predict_proba(X)[0]
    max_prob = max(probs)
    prediction = model.classes_[probs.argmax()]
    
    print("\n" + "="*50)
    print(" STEP 5: CONFIDENCE SCORE")
    print("="*50)
    print(f"Prediction: {prediction}")
    print(f"Confidence: {max_prob * 100:.2f}%")

    # ---------------------------------------------------------
    # STEP 6: FILTERING THRESHOLD
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print(" STEP 6: FILTERING LOGIC")
    print("="*50)
    
    # We set a strict rule: If Agent 1 is less than 40% confident, we block it.
    threshold = 0.40  
    passed_filter = False
    
    if max_prob < threshold:
        print(f" ALERT: Confidence ({max_prob * 100:.2f}%) is below the {threshold*100}% threshold.")
        print("Action: FILTERED OUT. (Too risky to send to the LLM)")
        passed_filter = False
    else:
        print(f" PASS: Confidence ({max_prob * 100:.2f}%) is above the {threshold*100}% threshold.")
        print("Action: ALLOWED. (Safe to proceed to LLM Generation)")
        passed_filter = True
        
    print("="*50 + "\n")
    
    return prediction, max_prob, passed_filter

if __name__ == "__main__":
    # Let's test it with our standard liver transplant example
    test_query = "What percentage of liver transplantation programs require patients to be abstinent?"
    test_evidence = "Doc ID 44265107: 32% of liver transplantation programs required patients to discontinue methadone treatment in 2001."
    
    calculate_confidence_and_filter(test_query, test_evidence)