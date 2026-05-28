from dotenv import load_dotenv
load_dotenv()

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from utils.prompts import RAG_PROMPT
from utils.retriever import retriever
from utils.llm import llm

prompt = PromptTemplate(
    template=RAG_PROMPT,
    input_variables=["context", "question"]
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={
        "prompt": prompt
    }
)

print("Research Assistant RAG Application")
print("Type 'exit' to quit")

while True:
    question = input("\nAsk research Question: ")

    if question.lower() == "exit":
        break

    response = qa_chain.invoke(question)

    print("\nAnswer:")
    print(response["result"])