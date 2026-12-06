
from sentence_transformers import SentenceTransformer
from pathlib import Path
import sys

# Access main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.append(str(PROJECT_ROOT))

# Import Step 3 chunking function
from step3_chunking.chunker import create_chunks

# Import Step 2 PDF extraction function
from app.pdf_loader import extract_text_from_pdf


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(chunks):

    # Extract text from every chunk
    texts = [chunk["text"] for chunk in chunks]

    # Convert text into numerical vectors
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


if __name__ == "__main__":

    pdf_path = PROJECT_ROOT / "documents" / "globalWarming.pdf"

    # Step 1: Extract PDF text
    pages = extract_text_from_pdf(pdf_path)

    # Step 2: Create chunks
    chunks = create_chunks(pages)

    # Step 3: Generate embeddings
    vectors = generate_embeddings(chunks)

    # Display embedding information
    print("\nTotal chunks:", len(chunks))

    print("Embedding shape:", vectors.shape)

    for i, vector in enumerate(vectors):

        print("\nChunk ID:", i)

        print("Vector dimensions:", len(vector))

        print("First 10 values:", vector[:10])
