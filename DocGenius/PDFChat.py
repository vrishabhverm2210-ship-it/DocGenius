from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
from PyPDF2 import PdfReader

from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains.question_answering import load_qa_chain


# Load API key from the .env file in this folder
load_dotenv(Path(__file__).resolve().parent / ".env")


# Streamlit page configuration
st.set_page_config(
    page_title="DocGenius: Document Generation AI",
    page_icon="📄"
)

st.header("Ask Your PDF 📄")
st.write("Upload a PDF and ask questions about its content.")


# Upload PDF
pdf = st.file_uploader("Upload your PDF", type="pdf")


if pdf is not None:

    # Step 1: Extract text from PDF
    pdf_reader = PdfReader(pdf)

    text = ""

    for page in pdf_reader.pages:
        text += page.extract_text() or ""

    if not text.strip():
        st.error("No readable text found in this PDF.")
        st.stop()

    # Step 2: Split text into chunks
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    chunks = text_splitter.split_text(text)

    # Step 3: Create local embeddings using Hugging Face
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Step 4: Store embeddings in FAISS
    knowledge_base = FAISS.from_texts(
        chunks,
        embeddings
    )

    st.success("PDF uploaded and processed successfully!")

    # Step 5: Take user's question
    query = st.text_input("Ask your question about your PDF")

    if query:

        # Step 6: Retrieve relevant chunks
        docs = knowledge_base.similarity_search(query)

        # Step 7: Initialize Groq LLM
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0
        )

        # Step 8: Create question-answering chain
        chain = load_qa_chain(
            llm,
            chain_type="stuff"
        )

        # Step 9: Generate answer
        response = chain.invoke(
            {
                "input_documents": docs,
                "question": query
            }
        )

        # Step 10: Display answer
        st.subheader("Answer")
        st.write(response["output_text"])