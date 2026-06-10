import os
from datasets import load_dataset

def fetch_datasets():
    print("Initializing Step 1: Universal Data Collection...\n")
    
    # 1. Load FEVER Dataset (Universal Knowledge)
    print(" Downloading FEVER (fever, v1.0)...")
    try:
        fever_ds = load_dataset("fever", "v1.0", split="train[:50000]")
        print(f" FEVER loaded successfully!")
        print(f"   -> Train samples (subset): {len(fever_ds)}")
    except Exception as e:
        print(f" Error loading FEVER: {e}")
        fever_ds = None

    print("-" * 50)

    # 2. Load HaluEval Dataset (General QA split)
    print(" Downloading HaluEval (pminervini/HaluEval, 'qa' config)...")
    try:
        halueval_ds = load_dataset("pminervini/HaluEval", "qa")
        print(f" HaluEval loaded successfully!")
        
        # Dynamically get the split names
        splits = list(halueval_ds.keys())
        for split in splits:
            print(f"   -> '{split}' samples: {len(halueval_ds[split])}")
            
    except Exception as e:
        print(f" Error loading HaluEval: {e}")
        halueval_ds = None
        
    print("-" * 50)

    return fever_ds, halueval_ds

if __name__ == "__main__":
    fever_data, halueval_data = fetch_datasets()
    
    if fever_data is not None and halueval_data is not None:
        print("\n Step 1 Complete! Both universal datasets are ready.")
        
        print("\n--- FEVER Data Schema ---")
        print(fever_data.column_names)
        
        print("\n--- HaluEval Data Schema ---")
        first_halu_split = list(halueval_data.keys())[0]
        print(halueval_data[first_halu_split].column_names)