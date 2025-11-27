from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

def create_embeddings():
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    print("Embedding model loaded successfully")
    return embeddings

def build_vector_store(chunks, embeddings, save_path="medical_faiss_index"):
    print("Building FAISS vector store...")
    print("This may take a few minutes...")
    
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    vectorstore.save_local(save_path)
    print(f"Vector store saved to {save_path}")
    
    return vectorstore

def load_vector_store(embeddings, load_path="medical_faiss_index"):
    print(f"Loading vector store from {load_path}...")
    vectorstore = FAISS.load_local(
        load_path, 
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("Vector store loaded successfully")
    return vectorstore

def test_retrieval(vectorstore, query="What are symptoms of diabetes?"):
    print(f"\nTesting retrieval with query: {query}")
    results = vectorstore.similarity_search(query, k=3)
    
    print(f"\nFound {len(results)} relevant documents")
    print(f"\nTop result preview:")
    print(results[0].page_content[:400])
    print(f"\nMedical Specialty: {results[0].metadata.get('medical_specialty', 'N/A')}")

if __name__ == "__main__":
    from data_preprocessing import load_and_preprocess_data, chunk_documents
    
    csv_path = "data/mtsamples.csv"
    
    docs = load_and_preprocess_data(csv_path)
    chunks = chunk_documents(docs)
    
    embeddings = create_embeddings()
    vectorstore = build_vector_store(chunks, embeddings)
    
    test_retrieval(vectorstore)