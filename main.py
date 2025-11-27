from data_preprocessing import load_and_preprocess_data, chunk_documents
from create_vector_store import create_embeddings, build_vector_store, load_vector_store
from rag_pipeline import setup_gemini_llm, create_rag_chain, query_rag_system
import os

def setup_pipeline():
    print("=" * 60)
    print("MEDICAL RAG QA SYSTEM - SETUP")
    print("=" * 60)
    
    csv_path = "data/mtsamples.csv"
    
    if not os.path.exists(csv_path):
        print(f"\nError: Dataset not found at {csv_path}")
        print("Please download mtsamples.csv from Kaggle and place it in the data/ folder")
        return None, None
    
    if os.path.exists("medical_faiss_index"):
        print("\nVector store already exists. Loading...")
        embeddings = create_embeddings()
        vectorstore = load_vector_store(embeddings)
    else:
        print("\nCreating vector store for the first time...")
        print("This will take a few minutes...\n")
        
        docs = load_and_preprocess_data(csv_path)
        chunks = chunk_documents(docs)
        
        embeddings = create_embeddings()
        vectorstore = build_vector_store(chunks, embeddings)
        
        print("\nVector store created successfully!")
    
    api_key = input("\nEnter your Gemini API key: ")
    llm = setup_gemini_llm(api_key)
    qa_chain = create_rag_chain(vectorstore, llm)
    
    print("\n" + "=" * 60)
    print("SYSTEM READY")
    print("=" * 60)
    
    return qa_chain, vectorstore

def interactive_mode(qa_chain):
    print("\nInteractive QA Mode")
    print("Type 'exit' to quit\n")
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break
        
        if not question.strip():
            continue
        
        try:
            answer, sources = query_rag_system(qa_chain, question)
            
            print("\n" + "-" * 60)
            print("ANSWER:")
            print(answer)
            
            print(f"\n\nSOURCES ({len(sources)} documents):")
            for i, doc in enumerate(sources, 1):
                specialty = doc.metadata.get('medical_specialty', 'Unknown')
                print(f"\n{i}. Medical Specialty: {specialty}")
                print(f"   Preview: {doc.page_content[:200]}...")
            print("-" * 60)
            
        except Exception as e:
            print(f"\nError: {str(e)}")

def main():
    qa_chain, vectorstore = setup_pipeline()
    
    if qa_chain is None:
        return
    
    while True:
        print("\n" + "=" * 60)
        print("OPTIONS:")
        print("1. Interactive QA Mode")
        print("2. Run Evaluation (30 queries)")
        print("3. Test Single Query")
        print("4. Exit")
        print("=" * 60)
        
        choice = input("\nSelect option (1-4): ")
        
        if choice == '1':
            interactive_mode(qa_chain)
        
        elif choice == '2':
            from evaluate_rag import evaluate_rag_system, calculate_metrics, save_evaluation_report, test_queries
            
            print("\nRunning evaluation on 30 queries...")
            results = evaluate_rag_system(qa_chain, test_queries)
            metrics = calculate_metrics(results)
            save_evaluation_report(results, metrics)
        
        elif choice == '3':
            question = input("\nEnter your question: ")
            answer, sources = query_rag_system(qa_chain, question)
            
            print(f"\nAnswer:\n{answer}")
            print(f"\nSources used: {len(sources)}")
        
        elif choice == '4':
            print("\nExiting...")
            break
        
        else:
            print("\nInvalid option. Please try again.")

if __name__ == "__main__":
    main()