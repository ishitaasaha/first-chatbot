
app.py
100%
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA


# =====================================================
# STEP 1 : Load PDF
# =====================================================
def load_pdf(file_path):
    print("\n========== STEP 1 : LOAD PDF ==========\n")

    loader = PyPDFLoader(file_path)
    documents = loader.load()

    print(f"Total Pages : {len(documents)}")
    print("\nFirst Page Preview:\n")
    print(documents[0].page_content[:500])

    return documents


# =====================================================
# STEP 2 : Split into Chunks
# =====================================================
def split_documents(documents):
    print("\n========== STEP 2 : SPLIT DOCUMENT ==========\n")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"Total Chunks Created : {len(chunks)}")
    print("\nFirst Chunk:\n")
    print(chunks[0].page_content)

    return chunks


# =====================================================
# STEP 3 : Create Embeddings
# =====================================================
def create_embeddings():
    print("\n========== STEP 3 : LOAD EMBEDDING MODEL ==========\n")

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Embedding model loaded successfully.\n")

    return embedding_model


# =====================================================
# STEP 4 : Create Vector Database
# =====================================================
def create_vector_store(chunks, embedding_model):
    print("\n========== STEP 4 : CREATE VECTOR DATABASE ==========\n")

    vector_db = FAISS.from_documents(chunks, embedding_model)

    print(f"Total Chunks Stored : {vector_db.index.ntotal}")

    return vector_db


# =====================================================
# STEP 5 : Create Retriever
# =====================================================
def create_retriever(vector_db):
    print("\n========== STEP 5 : CREATE RETRIEVER ==========\n")

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 3}
    )

    print("Retriever Created Successfully.")

    return retriever


# =====================================================
# STEP 6 : Load LLM
# =====================================================
def load_llm():
    print("\n========== STEP 6 : LOAD LLM ==========\n")

    llm = OllamaLLM(model="llama3.2")

    print("Llama 3.2 Loaded Successfully.")

    return llm


# =====================================================
# STEP 7 : Build RAG Pipeline
# =====================================================
def create_rag_pipeline(llm, retriever):
    print("\n========== STEP 7 : BUILD RAG ==========\n")

    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )

    print("RAG Pipeline Ready.\n")

    return rag_chain


# =====================================================
# STEP 8 : Chat Loop
# =====================================================
def chat(rag_chain):
    print("========== ASK QUESTIONS ==========\n")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("Ask Question : ")

        if question.lower() == "exit":
            print("\nGoodbye!\n")
            break

        result = rag_chain.invoke({"query": question})

        print("\nAnswer:")
        print(result["result"])
        print("-" * 60)


# =====================================================
# MAIN
# =====================================================
def main():

    documents = load_pdf("rag_doc.pdf")

    chunks = split_documents(documents)

    embedding_model = create_embeddings()

    # Show one embedding example
    sample_embedding = embedding_model.embed_query(chunks[0].page_content)

    print("\nEmbedding Dimension :", len(sample_embedding))
    print("First 10 Values :")
    print(sample_embedding[:10])

    vector_db = create_vector_store(chunks, embedding_model)

    retriever = create_retriever(vector_db)

    llm = load_llm()

    rag_pipeline = create_rag_pipeline(llm, retriever)

    chat(rag_pipeline)


if __name__ == "__main__":
    main()
Displaying app.py.