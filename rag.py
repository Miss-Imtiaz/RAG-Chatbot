from pypdf import PdfReader

def load_and_chunk(filepath, chunk_size=500):
    if filepath.endswith(".pdf"):
        reader = PdfReader(filepath)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
    else:
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
    
    # naive chunking: every chunk_size characters, on whitespace boundaries
    words = text.split()
    chunks = []
    current = []
    current_len = 0
    
    for word in words:
        current.append(word)
        current_len += len(word) + 1
        if current_len >= chunk_size:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
    
    if current:
        chunks.append(" ".join(current))
    
    return chunks

chunks = load_and_chunk("text.pdf")
print(f"Got {len(chunks)} chunks")
print(chunks[0])  # sanity check

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
chunk_vectors = vectorizer.fit_transform(chunks)
print(chunk_vectors.shape)

from sklearn.metrics.pairwise import cosine_similarity

def retrieve(question, top_k=3):
    question_vector = vectorizer.transform([question])
    similarities = cosine_similarity(question_vector, chunk_vectors)[0]
    top_indices = similarities.argsort()[::-1][:top_k]
    return [chunks[i] for i in top_indices]

results = retrieve("What is the Personal Software Process?")
for r in results:
    print("---")
    print(r[:200])  # print first 200 chars of each
results = retrieve("What is the result of case study?", top_k=1)
for r in results:
    print("---")
    print(r[:200])  # print first 200 chars of each
    
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def ask(question, top_k=3):
    retrieved_chunks = retrieve(question, top_k)
    context = "\n\n".join(retrieved_chunks)
    
    prompt = f"""Answer the question using ONLY the context below. If the context doesn't contain the answer, say "I don't know based on the provided context."

Context:
{context}

Question: {question}

Answer:"""
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response.choices[0].message.content

while True:
    q = input("\nAsk a question (or 'quit'): ")
    if q.lower() == "quit":
        break
    print(ask(q))