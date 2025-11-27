import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

def setup_gemini_llm(api_key, temperature=0.3):
    os.environ["GOOGLE_API_KEY"] = api_key
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-pro",
        temperature=temperature,
        convert_system_message_to_human=True
    )
    
    print("Gemini LLM initialized")
    return llm

def create_rag_chain(vectorstore, llm):
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    
    prompt_template = """You are a medical information assistant. Use the following pieces of context to answer the question. 
If you cannot find the answer in the context, say so clearly. Always cite which medical specialty the information comes from.

Context: {context}

Question: {question}

Provide a clear, accurate answer based on the context above. Include relevant medical specialty when applicable."""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    print("RAG chain created successfully")
    return qa_chain

def query_rag_system(qa_chain, question):
    print(f"\nProcessing question: {question}")
    result = qa_chain.invoke({"query": question})
    
    answer = result['result']
    sources = result['source_documents']
    
    return answer, sources

if __name__ == "__main__":
    from create_vector_store import create_embeddings, load_vector_store
    
    api_key = input("Enter your Gemini API key: ")
    
    embeddings = create_embeddings()
    vectorstore = load_vector_store(embeddings)
    
    llm = setup_gemini_llm(api_key)
    qa_chain = create_rag_chain(vectorstore, llm)
    
    test_question = "What are common symptoms of hypertension?"
    answer, sources = query_rag_system(qa_chain, test_question)
    
    print(f"\nAnswer: {answer}")
    print(f"\nNumber of sources used: {len(sources)}")
    print(f"\nSource specialties:")
    for i, doc in enumerate(sources, 1):
        print(f"  {i}. {doc.metadata.get('medical_specialty', 'Unknown')}")