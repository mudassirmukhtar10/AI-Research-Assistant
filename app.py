import streamlit as st
from src.rag_answer import (
    get_chroma_collection as _get_chroma_collection,
    get_embedding_model as _get_embedding_model,
    get_groq_client as _get_groq_client,
    stream_answer,
)

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📄",
    layout="wide",
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "selected_chat" not in st.session_state:
    st.session_state.selected_chat = None

st.title("📄 AI Research Assistant (RAG)")
st.caption("Ask questions grounded in indexed arXiv AI/ML research papers with source citations.")


@st.cache_resource
def get_embedding_model():
    return _get_embedding_model()


@st.cache_resource
def get_chroma_collection():
    return _get_chroma_collection()


@st.cache_resource
def get_groq_client():
    return _get_groq_client()


@st.cache_data
def get_categories() -> list[str]:
    try:
        data = get_chroma_collection().get(include=["metadatas"])
        cats = sorted({
            m.get("category")
            for m in (data.get("metadatas") or [])
            if m and m.get("category")
        })
        return ["All"] + cats if cats else ["All"]
    except Exception:
        return ["All"]


with st.sidebar:
    st.header("Retrieval Settings")
    selected_category = st.selectbox("Research Category", options=get_categories(), index=0)
    top_k = st.slider("Number of Excerpts (top_k)", min_value=1, max_value=8, value=3)
    st.markdown("---")
    st.markdown("**Stack:** ChromaDB • `all-MiniLM-L6-v2` • Groq")
    st.markdown("**Previous chats**")
    for chat_index, chat in enumerate(st.session_state.chat_history):
        chat_label = chat["question"].strip().replace("\n", " ")
        if len(chat_label) > 48:
            chat_label = f"{chat_label[:45]}..."
        if st.button(chat_label, key=f"select_chat_{chat_index}"):
            st.session_state.selected_chat = chat_index
    if st.button("Clear chat history", disabled=not st.session_state.chat_history):
        st.session_state.chat_history = []
        st.session_state.selected_chat = None

question = st.text_area(
    "Enter your research question:",
    placeholder="e.g., What is multi-head attention and why is it useful in Transformers?",
    height=100,
)
st.caption("For best retrieval accuracy, ask one focused research question at a time.")

if st.button("Generate Answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        try:
            with st.spinner("Searching indexed papers and generating answer..."):
                answer_stream, sources = stream_answer(
                    question=question.strip(),
                    top_k=top_k,
                    category=selected_category,
                    embedding_model=get_embedding_model(),
                    collection=get_chroma_collection(),
                    groq_client=get_groq_client(),
                )
                answer = st.write_stream(answer_stream)

            st.session_state.chat_history.append({
                "question": question.strip(),
                "answer": answer,
                "sources": sources,
            })
            st.session_state.selected_chat = len(st.session_state.chat_history) - 1
        except Exception as exc:
            st.error(f"Error: {exc}")
        else:
            st.rerun()

if st.session_state.selected_chat is not None:
    active_chat = st.session_state.chat_history[st.session_state.selected_chat]
    st.subheader("Answer")
    st.markdown(active_chat["answer"])

    st.subheader("Retrieved Sources")
    if not active_chat["sources"]:
        st.info("No source excerpts returned.")
    else:
        for idx, src in enumerate(active_chat["sources"], start=1):
            header = f"Source {idx}: {src['source_file']} (Page {src['page']} | {src['category']})"
            with st.expander(header):
                st.write(src["text"])
