# 📄 RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets you upload multiple PDF and Word documents and ask questions about them in natural language. Built with Python, Streamlit, and the Groq API.

## Features

- 📂 Upload multiple PDF and Word (`.docx`) files at once
- 🔍 Automatic text extraction and chunking
- 🧠 TF-IDF based semantic retrieval (no external vector database required)
- 🖼️ OCR fallback for scanned/image-based PDFs (via Tesseract)
- 💬 Clean chat interface powered by Streamlit
- ⚡ Fast inference using Groq's hosted LLaMA 3.3 70B model
- 🚫 Grounded answers — the model only answers from your documents, and says "I don't know" when the answer isn't present (no hallucination)

## How it works

1. **Extract** — text is pulled from each uploaded file. PDFs use `pypdf`; if a PDF has no extractable text (i.e. it's scanned), it falls back to OCR using `pytesseract` and `pdf2image`. Word files use `python-docx`.
2. **Chunk** — extracted text is split into smaller overlapping segments for retrieval.
3. **Vectorize** — all chunks are converted into TF-IDF vectors using `scikit-learn`.
4. **Retrieve** — when a question is asked, it's vectorized the same way, and compared against all chunks using cosine similarity to find the most relevant ones.
5. **Generate** — the top matching chunks are inserted into a prompt and sent to Groq's LLaMA 3.3 70B model, which answers using only that context.

## Tech stack

- [Streamlit](https://streamlit.io/) — web interface
- [Groq](https://groq.com/) — LLM inference (LLaMA 3.3 70B)
- [scikit-learn](https://scikit-learn.org/) — TF-IDF vectorization and cosine similarity
- [pypdf](https://pypdf.readthedocs.io/) — PDF text extraction
- [python-docx](https://python-docx.readthedocs.io/) — Word document text extraction
- [pytesseract](https://github.com/madmaze/pytesseract) + [pdf2image](https://github.com/Belval/pdf2image) — OCR for scanned PDFs

## Setup (local)

1. Clone the repo:
   ```bash
   git clone https://github.com/YOUR_USERNAME/rag-chatbot.git
   cd rag-chatbot
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Install OCR dependencies (required for scanned PDFs):
   - [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (Windows) or `sudo apt install tesseract-ocr` (Linux/Mac)
   - [Poppler](https://github.com/oschwartz10612/poppler-windows/releases) (Windows) or `sudo apt install poppler-utils` (Linux/Mac)
   - Update the paths in `app.py` (`pytesseract.pytesseract.tesseract_cmd` and `POPPLER_PATH`) to match your local install locations.

4. Add your Groq API key. Create a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

5. Run the app:
   ```bash
   python -m streamlit run app.py
   ```

## Deployment

This app is deployed on [Streamlit Community Cloud](https://share.streamlit.io). For deployment:

- `requirements.txt` lists Python dependencies
- `packages.txt` lists system-level dependencies (`tesseract-ocr`, `poppler-utils`) needed for OCR on the cloud server
- The Groq API key is set via Streamlit Cloud's **Secrets** manager, not committed to the repo

## Limitations

- Retrieval uses TF-IDF, which matches on word overlap rather than deep semantic meaning — it can occasionally retrieve tangentially related chunks (e.g. citations) alongside genuinely relevant ones.
- OCR accuracy depends on scan quality and is not perfect for low-quality or unusually formatted scans.
- Chunking is currently done by a fixed word count, not by semantic boundaries (e.g. paragraphs or sections).

## License

MIT