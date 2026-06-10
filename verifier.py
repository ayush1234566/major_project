import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

def train_ml_verifier():
    print("\nInitializing Agent 1: Fast ML Verifier Training...\n")
    
    data_path = "data/unified_claims.csv"
    
    if not os.path.exists(data_path):
        raise FileNotFoundError("Missing data file. Please run preprocess.py first.")
        
    # 1. Load Data
    print("⏳ Loading unified data...")
    df = pd.read_csv(data_path)
    
    # Drop any rows with missing text just to be safe
    df = df.dropna(subset=['candidate_answer', 'evidence', 'label']) 
    
    # 2. Prepare Text Features
    print("⏳ Extracting features (combining Evidence and Claim)...")
    text_features = "Evidence: " + df['evidence'].astype(str) + " Claim: " + df['candidate_answer'].astype(str)
    y = df['label']
    
    # 3. Train/Test Split (80% training, 20% testing)
    # We split the raw text FIRST to prevent data leakage into the vectorizer
    X_train_text, X_test_text, y_train, y_test = train_test_split(text_features, y, test_size=0.2, random_state=42)
    
    # 4. Train the TF-IDF Vectorizer (NEW STEP)
    print("🧠 Training Universal TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=5000)
    
    # Fit ONLY on training data, then transform both
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    
    # 5. Train the Logistic Regression Model
    print("⏳ Training Logistic Regression Model...")
    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(X_train, y_train)
    
    # 6. Evaluate the Model
    print("⏳ Evaluating Model Performance on unseen data...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*40)
    print("        📊 MODEL PERFORMANCE 📊")
    print("="*40)
    print(f"Overall Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred))
    print("="*40 + "\n")
    
    # 7. Save BOTH the Vectorizer and the Trained Model
    vectorizer_path = "data/tfidf_vectorizer.pkl"
    model_path = "data/ml_verifier_model.pkl"
    
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)
        
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
        
    print(f"✅ TF-IDF Vectorizer saved to: {vectorizer_path}")
    print(f"✅ Fast ML Verifier saved to: {model_path}")

if __name__ == "__main__":
    train_ml_verifier()
    print("\n🎉 Agent 1 (Fast Verifier) is fully trained on universal data and ready!")