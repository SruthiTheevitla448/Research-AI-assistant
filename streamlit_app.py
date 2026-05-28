import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from utils.prompts import RAG_PROMPT
from utils.llm import llm


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Research RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        color: white;
        font-size: 42px;
        font-weight: bold;
        margin-bottom: 10px;
    }

    .sub-title {
        text-align: center;
        color: #cbd5e1;
        margin-bottom: 30px;
        font-size: 18px;
    }

    .stChatMessage {
        border-radius: 12px;
        padding: 10px;
    }

    .stChatInputContainer {
        background-color: #0f172a;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# HEADER
# =========================

st.markdown(
    '<div class="main-title">🤖 Research RAG Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'Ask questions about Yoga, meditation, physical and mental health'
    '</div>',
    unsafe_allow_html=True
)


# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.header("📌 About")

    st.write(
        """
        This assistant uses:
        - LangChain
        - FAISS
        - HuggingFace Embeddings
        - Retrieval Augmented Generation (RAG)
        """
    )

    st.header("💡 Example Questions")

    st.markdown(
        """
        - What is yoga?
        - How did yoga evolve?
        - How does yoga help mental health?
        - What are benefits of meditation?
        """
    )


# ---------------- LOAD VECTORSTORE ----------------
@st.cache_resource
def load_vectorstore():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


vectorstore = load_vectorstore()


# =========================
# LOAD DATABASE
# =========================

try:

    vectorstore = load_vectorstore()

except Exception as e:

    st.error(f"Failed to load vector database: {e}")
    st.stop()


# =========================
# RETRIEVER
# =========================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 20
    }
)


# =========================
# PROMPT
# =========================

prompt = PromptTemplate(
    template=RAG_PROMPT,
    input_variables=["context", "question"]
)


# =========================
# QA CHAIN
# =========================

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={
        "prompt": prompt
    },
    return_source_documents=True
)


# =========================
# SESSION STATE
# =========================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================
# DISPLAY CHAT HISTORY
# =========================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander("📄 Source Documents"):

                for i, doc in enumerate(message["sources"]):

                    st.markdown(f"### Source {i + 1}")

                    source = doc.metadata.get(
                        "source",
                        "Unknown"
                    )

                    st.caption(f"Source: {source}")

                    st.write(
                        doc.page_content[:500] + "..."
                    )


# =========================
# CHAT INPUT
# =========================

question = st.chat_input(
    "Ask your research question..."
)


# =========================
# PROCESS QUESTION
# =========================

if question and question.strip():

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)

    # Assistant response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                response = qa_chain.invoke({
                    "query": question
                })

                answer = response["result"]

                # Handle no-answer case
                if (
                    "I could not find relevant information"
                    in answer
                ):

                    sources = []

                else:

                    sources = response[
                        "source_documents"
                    ]

                st.markdown(answer)

                # Display sources
                if sources:

                    with st.expander(
                        "📄 Source Documents"
                    ):

                        for i, doc in enumerate(sources):

                            st.markdown(
                                f"### Source {i + 1}"
                            )

                            source = doc.metadata.get(
                                "source",
                                "Unknown"
                            )

                            st.caption(
                                f"Source: {source}"
                            )

                            st.write(
                                doc.page_content[:500]
                                + "..."
                            )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(
                    f"Error generating answer: {e}"
                )
