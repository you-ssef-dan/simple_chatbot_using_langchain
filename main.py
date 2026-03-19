import streamlit as st
from PyPDF2 import PdfReader
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(override=True)

prompt_template =  """
Answer the following question based only on provided context
The context is about a condidat resume 
The context is delimited by <context> tag
The user question is delimited by <question> tag
If the answer is not found in the context, answer : JE NE SAIS PAS
<context>
{context}
</context>
<question>
{question}
</question>
"""

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)

def main():
    st.set_page_config(page_title="RAG", layout="wide")
    st.subheader("Retrieval Augmented Generation", divider="blue")

    with st.sidebar:
        st.sidebar.title("Data Loader")
        st.image("rag.png")
        pdf_docs = st.file_uploader(label="Load your pdfs", accept_multiple_files=True)
        if st.button("Submit"):
            with st.spinner("Loading..."):
                content=""
                for pdf in pdf_docs:
                    reader = PdfReader(pdf)
                    for page in reader.page:
                        content += page.extract_text()
                
                splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    chunk_size=512, chunk_overlap=16
                )
                chunks = splitter.split_text(content)
                st.write(chunks)


                embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
                
                vector_store = Chroma.from_text(
                    chunks,
                    embedding_model,
                    collection_name="data_collection",
                )
                
                retriever = vector_store.as_retriever(
                    kwargs= {"5":5}
                )

                st.session_state.retriever = retriever
    
    st.subheader("Chatbot")
    user_question = st.text_input("Ask your question")
    if user_question:
        context_docs = st.session_state.retriever.invoke(user_question)
        context_list = [d.page_content for d in context_docs]
        context = ". ".join(context_list)
        prompt =  prompt_template.format(context=context, question=user_question)
        
        response = llm.invoke(prompt)
        st.write(response.content)

if __name__ == "__main__":
    main()

