# studymate_app.py
import os
import io
import time
import uuid
import fitz  # PyMuPDF
import faiss
import streamlit as st
from typing import List, Tuple, Dict

# Embeddings
from sentence_transformers import SentenceTransformer

# Google Gemini API
import google.generativeai as genai

# ----------------------------
# Streamlit Page Config
# ----------------------------
st.set_page_config(
    page_title="StudyMate — PDF Q&A",
    page_icon="📚",
    layout="wide"
)

st.title("📚 StudyMate: AI-Powered PDF Q&A (Gemini Edition)")
st.caption("Upload PDFs ➜ Ask questions ➜ Get grounded answers with citations")

# ----------------------------
# Sidebar: Settings
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown("### Gemini API")
    api_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    if not api_key:
        st.error("Please set GEMINI_API_KEY in .streamlit/secrets.toml")
    else:
        genai.configure(api_key=api_key)

    # Retrieval settings
    st.subheader("Retrieval Parameters")
    top_k = st.slider("Top-K (retrieval)", 1, 10, 4, 1)
    csize = st.slider("Chunk size (chars)", 300, 1500, 900, 50)
    cover = st.slider("Chunk overlap (chars)", 0, 400, 150, 10)

    st.markdown("---")
    if st.button("🗑️ Clear Vector Index / Session"):
        for k in ["docs", "chunks", "metas", "index", "emb_model", "dim", "build_id"]:
            st.session_state.pop(k, None)
        st.success("Cleared! You can upload fresh PDFs now.")

# ----------------------------
# Utility functions
# ----------------------------
def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    text = " ".join(text.split())  # normalize whitespace
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        last_period = chunk.rfind(". ")
        if last_period > 0 and end != n and last_period > int(chunk_size * 0.6):
            end = start + last_period + 1
            chunk = text[start:end]
        chunks.append(chunk.strip())
        start = max(end - overlap, end)
    return [c for c in chunks if c]

def extract_pdf(file: io.BytesIO) -> List[Tuple[str, Dict]]:
    doc = fitz.open(stream=file.read(), filetype="pdf")
    out = []
    for i, page in enumerate(doc):
        text = page.get_text("text")
        if text and text.strip():
            out.append((text, {"page": i + 1}))
    return out

def ensure_embedder() -> SentenceTransformer:
    if "emb_model" not in st.session_state:
        with st.spinner("Loading SentenceTransformer..."):
            st.session_state.emb_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            st.session_state.dim = st.session_state.emb_model.get_sentence_embedding_dimension()
    return st.session_state.emb_model

def build_faiss_index(chunks: List[str]):
    emb_model = ensure_embedder()
    with st.spinner("Embedding & indexing chunks..."):
        embs = emb_model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embs)
    st.session_state.index = index
    st.session_state.dim = dim

def search(query: str, k: int) -> List[Tuple[int, float]]:
    if "index" not in st.session_state:
        return []
    emb_model = ensure_embedder()
    q_emb = emb_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, idxs = st.session_state.index.search(q_emb, k)
    results = []
    for i, sc in zip(idxs[0].tolist(), scores[0].tolist()):
        if i == -1:
            continue
        results.append((i, sc))
    return results

def make_prompt(question: str, contexts: List[Tuple[str, Dict]]) -> str:
    header = (
        "You are StudyMate, an academic assistant. Answer the user’s question using ONLY the provided context. "
        "If the answer is not contained in the context, say you don’t know. "
        "Cite sources as [Page N] where N is the page number shown with each context.\n\n"
        "=== CONTEXT ===\n"
    )
    ctx_blocks = []
    for i, (txt, meta) in enumerate(contexts, 1):
        page = meta.get("page", "?")
        ctx_blocks.append(f"[Page {page}] {txt}")
    context_blob = "\n\n".join(ctx_blocks[:10])
    footer = (
        "\n\n=== QUESTION ===\n"
        f"{question}\n\n"
        "=== INSTRUCTIONS ===\n"
        "- Be concise and precise.\n"
        "- Use bullet points or short paragraphs.\n"
        "- Include citations like [Page N] right after claims.\n"
    )
    return header + context_blob + footer

def call_gemini(prompt: str) -> str:
    try:
        model = genai.GenerativeModel("gemini-pro")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"⚠️ Gemini call failed: {e}"

# ----------------------------
# Main UI: Upload, Index, Q&A
# ----------------------------
st.subheader("1) Upload PDFs")
uploaded_files = st.file_uploader(
    "Upload one or more academic PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    docs = st.session_state.get("docs", [])
    for up in uploaded_files:
        try:
            docs.extend(extract_pdf(up))
        except Exception as e:
            st.error(f"Failed to read {up.name}: {e}")

    st.session_state.docs = docs
    st.success(f"Loaded {len(docs)} text pages from {len(uploaded_files)} file(s).")

    if st.button("🔧 Chunk & Index"):
        all_chunks, metas = [], []
        for txt, meta in docs:
            for ch in chunk_text(txt, chunk_size=csize, overlap=cover):
                all_chunks.append(ch)
                metas.append(meta.copy())
        if not all_chunks:
            st.warning("No text found to index.")
        else:
            build_faiss_index(all_chunks)
            st.session_state.chunks = all_chunks
            st.session_state.metas = metas
            st.session_state.build_id = str(uuid.uuid4())[:8]
            st.success(f"Indexed {len(all_chunks)} chunks. Build ID: {st.session_state.build_id}")

# Query section
st.subheader("2) Ask a Question")
query = st.text_input("Type your academic question")

k = st.number_input("Retrieve top-k", min_value=1, max_value=10, value=top_k, step=1)
ask_btn = st.button("💬 Answer")

if ask_btn:
    if not query.strip():
        st.warning("Please enter a question.")
    elif "index" not in st.session_state or "chunks" not in st.session_state:
        st.warning("Please upload PDFs and build the vector index first.")
    else:
        hits = search(query, int(k))
        if not hits:
            st.info("No results found.")
        else:
            contexts = []
            for idx, score in hits:
                txt = st.session_state.chunks[idx]
                meta = st.session_state.metas[idx]
                contexts.append((txt, meta))

            prompt = make_prompt(query, contexts)
            with st.spinner("Contacting Google Gemini…"):
                answer = call_gemini(prompt)

            if answer:
                st.markdown("### ✅ Answer")
                st.write(answer)

                with st.expander("🔎 Retrieved Context"):
                    for i, ((txt, meta), (_, score)) in enumerate(zip(contexts, hits), 1):
                        page = meta.get("page", "?")
                        st.markdown(f"**#{i} — [Page {page}] • Score: {score:.3f}**")
                        st.write(txt[:1500] + ("…" if len(txt) > 1500 else ""))

# ----------------------------
# Footer
# ----------------------------
with st.expander("ℹ️ Help & Notes"):
    st.markdown(
        """
**How it works**

1. **PDF Extraction (PyMuPDF)** – Extracts text from PDFs.  
2. **Chunk & Index** – Splits text into overlapping chunks, embeds them with `all-MiniLM-L6-v2`, and indexes using FAISS.  
3. **RAG Prompt** – Inserts top-k chunks into a prompt for grounded answers with citations.  
4. **LLM Generation (Google Gemini)** – Sends the prompt to Gemini-Pro for the answer.
        """
    )

st.markdown("<hr/>", unsafe_allow_html=True)
st.caption("Made with ❤️ using Streamlit, FAISS, SentenceTransformers & Google Gemini")
