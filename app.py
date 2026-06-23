import streamlit as st
import os
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pytesseract
from pdf2image import convert_from_bytes

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH = r"C:\poppler\poppler-26.02.0\Library\bin"

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

st.set_page_config(page_title="RAG Chatbot", page_icon="📄")
st.title("📄 Chat with your document")
st.sidebar.header("Upload documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or Word files",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

def ocr_pdf(file):
    file.seek(0)
    images = convert_from_bytes(file.read(), poppler_path=POPPLER_PATH)
    text = ""
    for img in images:
        text += pytesseract.image_to_string(img)
    return text

def extract_text(file):
    if file.name.endswith(".pdf"):
        file.seek(0)
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""

        if not text.strip():
            text = ocr_pdf(file)
        return text

    elif file.name.endswith(".docx"):
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs)

    return ""

def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks, current, current_len = [], [], 0
    for word in words:
        current.append(word)
        current_len += len(word) + 1
        if current_len >= chunk_size:
            chunks.append(" ".join(current))
            current, current_len = [], 0
    if current:
        chunks.append(" ".join(current))
    return chunks

@st.cache_resource(show_spinner="Processing documents (OCR may take a minute for scanned files)...")
def setup(files):
    all_chunks = []
    skipped = []
    for file in files:
        text = extract_text(file)
        if not text.strip():
            skipped.append(file.name)
            continue
        file_chunks = chunk_text(text)
        all_chunks.extend(file_chunks)

    if not all_chunks:
        return None, None, None, skipped

    vectorizer = TfidfVectorizer()
    chunk_vectors = vectorizer.fit_transform(all_chunks)
    return all_chunks, vectorizer, chunk_vectors, skipped

if uploaded_files:
    chunks, vectorizer, chunk_vectors, skipped = setup(uploaded_files)

    if skipped:
        st.sidebar.warning(f"Couldn't extract text from: {', '.join(skipped)}")

    if chunks is None:
        st.error("No readable text found in any uploaded file.")
        st.stop()

    st.sidebar.success(f"Processed into {len(chunks)} chunks")
else:
    st.info("👈 Upload some documents to get started")
    st.stop()

def retrieve(question, top_k=3):
    q_vec = vectorizer.transform([question])
    sims = cosine_similarity(q_vec, chunk_vectors)[0]
    top_idx = sims.argsort()[::-1][:top_k]
    return [chunks[i] for i in top_idx]

def ask(question, top_k=3):
    retrieved = retrieve(question, top_k)
    context = "\n\n".join(retrieved)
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

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if question := st.chat_input("Ask something about your document..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask(question)
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})