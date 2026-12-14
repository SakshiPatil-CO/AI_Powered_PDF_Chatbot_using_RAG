import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="PDF Chatbot (RAG)", page_icon="📄")
st.title("📄 AI-Powered PDF Chatbot using RAG")

# ---------- Sidebar: API key + settings ----------
with st.sidebar:
    api_key = st.text_input(
        "Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", "")
    )
    model_name = st.text_input("Groq model", value="openai/gpt-oss-120b")
    chunk_size = st.slider("Chunk size", 300, 1500, 800, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 300, 150, 50)
    top_k = st.slider("Top-k chunks to retrieve", 1, 8, 4)
    st.caption("Free key: console.groq.com")


# ---------- Step 1: embedding model (loaded once) ----------
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# ---------- Step 2: load PDF -> chunk -> embed -> FAISS ----------
def build_vectorstore(uploaded_files, chunk_size, chunk_overlap):
    docs = []
    for f in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.read())
            path = tmp.name
        pages = PyPDFLoader(path).load()  # one Document per page (with page metadata)
        for p in pages:
            p.metadata["source"] = f.name
        docs.extend(pages)
        os.remove(path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    vs = FAISS.from_documents(chunks, get_embeddings())
    return vs, len(docs), len(chunks)


# ---------- Step 3: retrieve + generate ----------
PROMPT = """You are a helpful assistant. Answer the question ONLY using the context below.
If the answer is not in the context, say "I could not find this in the document."

Context:
{context}

Chat history:
{history}

Question: {question}

Answer:"""


def answer_question(vs, question, history, api_key, top_k, model_name):
    docs = vs.similarity_search(question, k=top_k)
    context = "\n\n".join(
        f"[Page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs
    )
    hist = "\n".join(f"{r}: {m}" for r, m in history[-6:])
    llm = ChatGroq(model=model_name, temperature=0, groq_api_key=api_key)
    resp = llm.invoke(
        PROMPT.format(context=context, history=hist, question=question)
    )
    return resp.content, docs


# ---------- UI ----------
files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)

if st.button("Process documents", disabled=not files):
    with st.spinner("Reading, chunking and embedding..."):
        vs, n_pages, n_chunks = build_vectorstore(files, chunk_size, chunk_overlap)
        st.session_state.vs = vs
        st.session_state.messages = []
    st.success(f"Done! {n_pages} pages -> {n_chunks} chunks indexed.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for role, msg in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(msg)

question = st.chat_input("Ask something about your PDF...")
if question:
    if "vs" not in st.session_state:
        st.warning("Upload and process a PDF first.")
    elif not api_key:
        st.warning("Enter your Groq API key in the sidebar.")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                ans, src = answer_question(
                    st.session_state.vs,
                    question,
                    st.session_state.messages,
                    api_key,
                    top_k,
                    model_name,
                )
            st.markdown(ans)
            with st.expander("Sources"):
                for d in src:
                    st.caption(
                        f"{d.metadata.get('source')} - page {d.metadata.get('page', 0) + 1}"
                    )
                    st.write(d.page_content[:300] + "...")
        st.session_state.messages.append(("user", question))
        st.session_state.messages.append(("assistant", ans))
