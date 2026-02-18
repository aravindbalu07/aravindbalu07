from __future__ import annotations

import io

import streamlit as st
from dotenv import load_dotenv

from db import authenticate, init_db
from rag_service import RAGService

load_dotenv()
init_db()

st.set_page_config(page_title="Admin/User RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 RAG Chatbot (Admin + User)")

if "auth" not in st.session_state:
    st.session_state.auth = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "rag" not in st.session_state:
    st.session_state.rag = None


def get_rag() -> RAGService:
    if st.session_state.rag is None:
        st.session_state.rag = RAGService()
    return st.session_state.rag


if st.session_state.auth is None:
    with st.form("login"):
        st.subheader("Login")
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        user = authenticate(email, password)
        if not user:
            st.error("Invalid credentials")
        else:
            st.session_state.auth = {
                "id": user.id,
                "email": user.email,
                "is_admin": user.is_admin,
            }
            st.success("Logged in successfully")
            st.rerun()

    st.info(
        "Default credentials are loaded from .env: admin@example.com/admin123 and user@example.com/user123"
    )
    st.stop()

user = st.session_state.auth
st.caption(f"Logged in as: {user['email']} ({'admin' if user['is_admin'] else 'user'})")

col1, col2 = st.columns([1, 5])
with col1:
    if st.button("Logout"):
        st.session_state.auth = None
        st.session_state.chat_history = []
        st.rerun()

with col2:
    st.write("Use admin to upload PDFs. Users can only chat against indexed docs.")

rag = get_rag()

if user["is_admin"]:
    st.subheader("Admin: Upload PDFs")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Index PDFs"):
        total_chunks = 0
        with st.spinner("Indexing documents to Pinecone..."):
            for uploaded in uploaded_files:
                chunks = rag.upload_pdf(uploaded.name, io.BytesIO(uploaded.getvalue()))
                total_chunks += chunks
        st.success(f"Indexed {len(uploaded_files)} file(s) and {total_chunks} chunks.")

st.subheader("User Chat")
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a question from the uploaded PDFs")
if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, sources = rag.answer(prompt, st.session_state.chat_history)
                st.markdown(answer)
                if sources:
                    st.caption("Sources: " + ", ".join(sources))
            except KeyError as exc:
                missing = str(exc).strip("'")
                answer = f"Missing required environment variable: {missing}"
                st.error(answer)
            except Exception as exc:  # noqa: BLE001
                answer = f"Unexpected error: {exc}"
                st.error(answer)

    st.session_state.chat_history.append({"role": "assistant", "content": answer})
