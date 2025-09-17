import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import json
import os


def create_and_save_embeddings():
    DATA_DIR = "data"
    CSV_PATH = os.path.join(DATA_DIR, "Pharma.csv")
    EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embed.npy")
    JSON_DATA_PATH = os.path.join(DATA_DIR, "college_data.json")

    print("Loading dataset...")
    df = pd.read_csv(CSV_PATH)
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    print("Detected columns:", df.columns.tolist())

    # Map possible variations
    name_col = next((c for c in df.columns if "clg" in c or "college" in c or "name" in c), None)
    state_col = next((c for c in df.columns if "state" in c), None)
    rating_col = next((c for c in df.columns if "rating" in c or "rank" in c or "score" in c), None)

    if not name_col or not state_col or not rating_col:
        raise ValueError("Could not find suitable columns for name, state, and rating in CSV.")

    # Build description
    df['full_description'] = (
        df[name_col].astype(str) +
        " located in " + df[state_col].astype(str) +
        ". Rated " + df[rating_col].astype(str) + "."
    )

    print("Loading embedding model (this may take a moment)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("Generating embeddings for the dataset...")
    embeddings = model.encode(df['full_description'].tolist(), show_progress_bar=True)

    print(f"Saving embeddings to {EMBEDDINGS_PATH}...")
    np.save(EMBEDDINGS_PATH, embeddings)

    college_data = df.to_dict(orient='records')
    with open(JSON_DATA_PATH, "w") as f:
        json.dump(college_data, f, indent=2)

    print("Embeddings and data have been created successfully.")


if __name__ == "__main__":
    create_and_save_embeddings()
