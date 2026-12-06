
import json
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from step3_chunking.chunker import create_chunks
from step4_embeddings.embeddings import generate_embeddings
from app.pdf_loader import extract_text_from_pdf


def save_embeddings(chunks, embeddings):

    storage_folder = PROJECT_ROOT / "vector_store"
    storage_folder.mkdir(exist_ok=True)

    # Save numerical vectors
    np.save(storage_folder / "embeddings.npy", embeddings)

    # Save original text and metadata
    with open(storage_folder / "chunks.json", "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("Embeddings saved successfully!")
    print("Chunks saved successfully!")


if __name__ == "__main__":

    pdf_path = PROJECT_ROOT / "documents" / "globalWarming.pdf"

    # Step 1: Extract PDF text
    pages = extract_text_from_pdf(pdf_path)

    # Step 2: Create chunks
    chunks = create_chunks(pages)

    # Step 3: Generate embeddings
    embeddings = generate_embeddings(chunks)

    # Step 4: Save embeddings and chunks
    save_embeddings(chunks, embeddings)
