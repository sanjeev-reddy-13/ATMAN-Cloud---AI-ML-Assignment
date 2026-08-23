import streamlit as st

from src.rag import ask_question


st.set_page_config(page_title="RAG Document Q&A", page_icon="search", layout="wide")

st.title("RAG Document Q&A")
st.caption("Ask questions over the provided Atman assignment PDFs and inspect every cited source.")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Question", placeholder="Example: What is the SLA for priority 1 incidents?")
top_k = st.slider("Number of source chunks", min_value=2, max_value=8, value=4)

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving sources and generating an answer..."):
        result = ask_question(question.strip(), top_k=top_k)
        st.session_state.history.insert(0, result)

    st.subheader("Answer")
    st.write(result["answer"])
    st.caption(f"Answer mode: {result['answer_mode']}")

    st.subheader("Sources")
    for number, source in enumerate(result["sources"], start=1):
        with st.expander(
            f"[{number}] {source['document']} page {source['page']} "
            f"(score {source['score']:.3f})"
        ):
            st.code(source["text"], language="text")

if st.session_state.history:
    st.divider()
    st.subheader("Conversation History")
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()

    for item in st.session_state.history[:10]:
        with st.expander(item["question"]):
            st.write(item["answer"])
            st.caption(f"Answer mode: {item['answer_mode']}")
