import os
import pandas as pd
from data_collect import fetch_datasets

def preprocess_data(fever_ds, halueval_ds):
    print("\nInitializing Step 2: Preprocessing...\n")
    unified_data = []

    # ---------------------------------------------------------
    # 1. Process FEVER Dataset
    # ---------------------------------------------------------
    print(" Formatting FEVER data...")
    for row in fever_ds:
        claim = str(row.get('claim', '')).strip()
        if not claim:
            continue

        raw_label = str(row.get('label', '')).upper()
        
        # We align FEVER's labels EXACTLY with HaluEval's labels.
        if raw_label in ["SUPPORTS", "SUPPORT"]:
            label = "SUPPORTED"
        elif raw_label in ["REFUTES", "CONTRADICT"]:
            label = "HALLUCINATED" # Unified from "REFUTED"
        else:
            continue # We skip "NOT ENOUGH INFO" to keep training strict

        # FEVER's v1.0 split uses URLs instead of raw text. 
        # We simulate the evidence string to train the TF-IDF structure.
        evidence = f"Wikipedia context regarding: {claim}"

        unified_data.append({
            "source": "fever",
            "query": "Verify the following claim based on the evidence.",
            "candidate_answer": claim,
            "evidence": evidence,
            "label": label
        })

    # ---------------------------------------------------------
    # 2. Process HaluEval Dataset
    # ---------------------------------------------------------
    print(" Formatting HaluEval data...")
    first_halu_split = list(halueval_ds.keys())[0]
    
    # Take a subset to keep the pipeline fast
    subset_size = min(2000, len(halueval_ds[first_halu_split]))
    
    for row in halueval_ds[first_halu_split].select(range(subset_size)):
        question = str(row.get('question', ''))
        evidence = str(row.get('knowledge', ''))
        right_answer = str(row.get('right_answer', ''))
        hallucinated_answer = str(row.get('hallucinated_answer', ''))

        # Create one row for the CORRECT answer
        if right_answer.strip():
            unified_data.append({
                "source": "halueval",
                "query": question,
                "candidate_answer": right_answer,
                "evidence": evidence,
                "label": "SUPPORTED"
            })

        # Create a second row for the HALLUCINATED answer
        if hallucinated_answer.strip():
            unified_data.append({
                "source": "halueval",
                "query": question,
                "candidate_answer": hallucinated_answer,
                "evidence": evidence,
                "label": "HALLUCINATED"
            })

    # Convert to a Pandas DataFrame
    df = pd.DataFrame(unified_data)
    
    print(f" Formatting complete! Total unified records: {len(df)}")
    return df

if __name__ == "__main__":
    # This automatically runs Step 1 first!
    fever_data, halueval_data = fetch_datasets()
    
    if fever_data and halueval_data:
        processed_df = preprocess_data(fever_data, halueval_data)
        
        # Save to CSV
        os.makedirs("data", exist_ok=True)
        save_path = "data/unified_claims.csv"
        processed_df.to_csv(save_path, index=False)
        
        print(f"\n Step 2 Complete! Unified data saved to: {save_path}")
        print("\n--- Preview of Unified Data ---")
        print(processed_df[['source', 'label', 'candidate_answer']].head())
        
        print("\n--- Final Label Distribution ---")
        print(processed_df['label'].value_counts())