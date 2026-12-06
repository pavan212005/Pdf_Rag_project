
import sys
from pathlib import Path
import ollama

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from step6_search.search import semantic_search


def generate_answer(question):

    # Step 1: Retrieve relevant text from PDF
    results = semantic_search(question, top_k=3)

    # Step 2: Combine retrieved text
    context = "\n\n".join(
        result["text"] for result in results
    )

    # Step 3: Prepare prompt for Ollama
    prompt = f"""
You are a helpful assistant answering questions
from a PDF document.

Use ONLY the information provided in the context.

If the answer is not available in the context,
say: "The answer is not available in the document."

Context:
{context}

Question:
{question}

Answer:
"""

    # Step 4: Send prompt to local Ollama model
    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


if __name__ == "__main__":

    print("===== PDF QUESTION ANSWERING SYSTEM =====")

    while True:

        question = input("\nAsk a question about your PDF (type exit to stop): ")

        if question.lower() == "exit":
            print("Program stopped.")
            break

        answer = generate_answer(question)

        print("\n===== GENERATED ANSWER =====")
        print(answer)
