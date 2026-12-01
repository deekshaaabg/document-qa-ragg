import os
import time

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


def read_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text


def split_into_chunks(text, chunk_size=1500, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    all_embeddings = []
    batch_size = 10
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        while True:
            try:
                result = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                break
            except Exception as e:
                if "429" in str(e):
                    print("Limit reached, waiting 65 seconds...")
                    time.sleep(65)
                else:
                    raise
        for e in result.embeddings:
            all_embeddings.append(e.values)
        print(f"Embedded {len(all_embeddings)} of {len(texts)}")
        if i + batch_size < len(texts):
            time.sleep(10)  # pause only between batches
    return all_embeddings


def get_chunk_vectors(chunks):
    # Reuse saved embeddings if we already made them
    if os.path.exists("vectors.npy"):
        saved = np.load("vectors.npy")
        if len(saved) == len(chunks):
            print("Loaded saved embeddings.")
            return saved
    vectors = np.array(embed_texts(chunks))
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save("vectors.npy", vectors)
    return vectors


def find_relevant_chunks(question, chunks, chunk_vectors, top_k=3):
    q_vector = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    q = np.array(q_vector)
    q = q / np.linalg.norm(q)

    scores = chunk_vectors @ q
    best = np.argsort(scores)[::-1][:top_k]
    return [(chunks[i], scores[i]) for i in best]


def answer_question(question, chunks, chunk_vectors):
    results = find_relevant_chunks(question, chunks, chunk_vectors)
    context = "\n\n".join(chunk for chunk, score in results)

    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I could not find this in the document."

Context:
{context}

Question: {question}

Answer:"""

    for attempt in range(3):
        for model in MODELS:
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                )
                return response.text
            except Exception as e:
                msg = str(e)
                if "404" in msg:
                    print(f"{model} not available, trying the next one...")
                elif "503" in msg or "429" in msg:
                    print(f"{model} is busy, trying the next one...")
                else:
                    raise
        print("All models busy, waiting 15 seconds...")
        time.sleep(15)
    return "Sorry, the AI servers are too busy right now. Please try again in a few minutes."


if __name__ == "__main__":
    text = read_pdf("sample.pdf")
    chunks = split_into_chunks(text)
    print("Total chunks:", len(chunks))

    vectors = get_chunk_vectors(chunks)

    question = "What is machine learning?"
    print("\nQuestion:", question)
    print("\nAnswer:", answer_question(question, chunks, vectors))