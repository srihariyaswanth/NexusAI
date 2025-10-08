import os
import streamlit as st
import pickle
import time
import langchain
from langchain_groq import ChatGroq  # <-- ADDED for Llama 3
from langchain_huggingface import HuggingFaceEmbeddings# <-- ADDED for free embeddings
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.chains.qa_with_sources.loading import load_qa_with_sources_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import UnstructuredURLLoader
from langchain.vectorstores import FAISS
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_community.document_loaders import WikipediaLoader

from dotenv import load_dotenv
load_dotenv()

st.title("News Research Tool📈")
st.sidebar.title("News Article Urls")

urls=[]
for i in range (3):
    url=st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked=st.sidebar.button("Process URLs")
file_path="faiss_store_groqai.pkl"
main_placeholder=st.empty()
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0.7
)
if process_url_clicked:
    #load data
    loader=UnstructuredURLLoader(urls=urls)
    main_placeholder.text("Data loading...started..☑️☑️☑️")
    data=loader.load()
    #split data
    main_placeholder.text("Text splitter...started..☑️☑️☑️")
    text_splitter=RecursiveCharacterTextSplitter(
        separators=['\n\n','\n','.',','],
        chunk_size=1000
    )
    docs= text_splitter.split_documents(data)
    #create embeddings and save it to faiss index

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore=FAISS.from_documents(docs,embeddings)
    main_placeholder.text("Embedding vector started building..☑️☑️☑️")
    time.sleep(2)
    #save the faiss index to a pickle file
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore,f)

query= main_placeholder.text_input("Question :")
if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstoree=pickle.load(f)
            chain=RetrievalQAWithSourcesChain.from_llm(llm=llm,retriever=vectorstoree.as_retriever( search_type="mmr",search_kwargs={"k": 5}),return_source_documents=True)
            result=chain({"question":query},return_only_outputs=True)
            # # New and Improved Code
            # vectorstoree = pickle.load(f)

            # # Set up the Multi-Query Retriever
            # retriever_from_llm = MultiQueryRetriever.from_llm(
            #  retriever=vectorstoree.as_retriever(search_kwargs={"k": 5}), llm=llm)

            # # Create the chain using the new, advanced retriever
            # chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=retriever_from_llm,
            # return_source_documents=True)
            # result = chain.invoke(query)
            #{"answer": "","sources": []}
            st.header("answer")
            st.subheader(result["answer"])

            #display sources if available
            sources = result.get("source_documents", [])
            if sources:
                st.subheader("Sources: ")
                unique_sources = set()
                for doc in sources:
                    # Add the source URL from metadata to the set
                     unique_sources.add(doc.metadata['source'])
                for source in unique_sources:
                    st.write(source)
