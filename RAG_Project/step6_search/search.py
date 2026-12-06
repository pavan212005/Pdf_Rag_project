
import json
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def semantic_search(question, top_k=3):

    storage_folder = PROJECT_ROOT / "vector_store"

    # Load saved embeddings
    embeddings = np.load(storage_folder / "embeddings.npy")

    # Load saved text chunks
    with open(storage_folder / "chunks.json", "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Convert question into an embedding
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Calculate similarity scores
    scores = np.dot(embeddings, question_embedding[0])

    # Get top matching chunks
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "chunk_id": chunks[index]["chunk_id"],
            "page": chunks[index]["page"],
            "score": float(scores[index]),
            "text": chunks[index]["text"]
        })

    return results


if __name__ == "__main__":

    question = input("Ask a question about your PDF: ")

    results = semantic_search(question)

    print("\n===== SEARCH RESULTS =====")

    for result in results:
        print("\nChunk ID:", result["chunk_id"])
        print("Page:", result["page"])
        print("Similarity Score:", round(result["score"], 4))
        print("Text:", result["text"])
        print("-" * 60)
