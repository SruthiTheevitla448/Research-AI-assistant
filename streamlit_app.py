import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from utils.prompts import RAG_PROMPT
from utils.llm import llm

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="HR RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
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

    section[data-testid="stSidebar"] {
        background-color: #111827;
    }

    section[data-testid="stSidebar"] * {
        color: white;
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

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🤖 Research RAG Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Ask questions about Yoga, its origin, meditation, its benefits in physical and mental health </div>',
    unsafe_allow_html=True
)

# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.header("📌 About")

    st.write(
        """
        This Research Assistant uses:
        - LangChain
        - FAISS Vector DB
        - HuggingFace Embeddings
        - LLM-based Question Answering
        """
    )

    st.header("💡 Example Questions")

    st.markdown(
        """
        - What is Yoga?
        - How does yoga evolve?
        - How does yoga help in anxiety?
        - Does meditation help in calming the mind and body?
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

# ---------------- RETRIEVER ----------------
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ---------------- PROMPT ----------------
prompt = PromptTemplate(
    template=RAG_PROMPT,
    input_variables=["question"]
)

# ---------------- QA CHAIN ----------------
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={
        "prompt": prompt
    },
    return_source_documents=True
)

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- DISPLAY CHAT HISTORY ----------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message:

            with st.expander("📄 Source Documents"):

                for i, doc in enumerate(message["sources"]):

                    st.markdown(f"### Source {i + 1}")
                    st.write(doc.page_content[:1000])

# ---------------- CHAT INPUT ----------------
question = st.chat_input("Ask your Research question...")

# ---------------- PROCESS QUESTION ----------------
if question:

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

            response = qa_chain.invoke(question)

            answer = response["result"]
             # Check if no relevant information was found
            if "I could not find relevant information" in answer:
                  sources = []
            else:
                  sources = response["source_documents"]

            st.markdown(answer)
            if sources:

             with st.expander("📄 Source Documents"):

                for i, doc in enumerate(sources):

                    st.markdown(f"### Source {i + 1}")
                    st.write(doc.page_content[:1000])

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })

