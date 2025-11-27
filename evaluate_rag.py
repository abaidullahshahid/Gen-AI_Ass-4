import json
import time
from datetime import datetime

test_queries = [
    "What are the symptoms of diabetes?",
    "How is hypertension diagnosed?",
    "What causes chest pain?",
    "What are treatment options for asthma?",
    "What is the procedure for appendectomy?",
    "What medications are used for depression?",
    "What are signs of a heart attack?",
    "How is pneumonia treated?",
    "What causes chronic kidney disease?",
    "What are symptoms of thyroid disorders?",
    "How is arthritis managed?",
    "What is the recovery time for knee surgery?",
    "What are complications of obesity?",
    "How is COPD diagnosed?",
    "What causes migraine headaches?",
    "What are treatment options for back pain?",
    "How is anemia treated?",
    "What are symptoms of liver disease?",
    "What causes sleep apnea?",
    "How is osteoporosis prevented?",
    "What are signs of stroke?",
    "How is bronchitis treated?",
    "What causes joint pain?",
    "What are symptoms of allergies?",
    "How is high cholesterol managed?",
    "What causes vertigo?",
    "What are treatment options for GERD?",
    "How is skin cancer detected?",
    "What causes chronic fatigue?",
    "What are symptoms of urinary tract infection?"
]

def evaluate_rag_system(qa_chain, queries):
    results = []
    
    print(f"\n{'='*60}")
    print(f"Starting evaluation with {len(queries)} queries")
    print(f"{'='*60}\n")
    
    for i, query in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] Processing: {query[:50]}...")
        
        start_time = time.time()
        
        try:
            result = qa_chain.invoke({"query": query})
            answer = result['result']
            sources = result['source_documents']
            
            response_time = time.time() - start_time
            
            specialties = [doc.metadata.get('medical_specialty', 'Unknown') 
                         for doc in sources]
            
            eval_result = {
                'query_id': i,
                'query': query,
                'answer': answer,
                'num_sources': len(sources),
                'specialties': list(set(specialties)),
                'response_time': round(response_time, 2),
                'success': True
            }
            
            print(f"    ✓ Completed in {response_time:.2f}s | Sources: {len(sources)}")
            
        except Exception as e:
            eval_result = {
                'query_id': i,
                'query': query,
                'answer': f"Error: {str(e)}",
                'num_sources': 0,
                'specialties': [],
                'response_time': 0,
                'success': False
            }
            print(f"    ✗ Failed: {str(e)}")
        
        results.append(eval_result)
        time.sleep(1)
    
    return results

def calculate_metrics(results):
    total = len(results)
    successful = sum(1 for r in results if r['success'])
    
    avg_response_time = sum(r['response_time'] for r in results if r['success']) / successful if successful > 0 else 0
    avg_sources = sum(r['num_sources'] for r in results if r['success']) / successful if successful > 0 else 0
    
    all_specialties = []
    for r in results:
        if r['success']:
            all_specialties.extend(r['specialties'])
    
    specialty_counts = {}
    for spec in all_specialties:
        specialty_counts[spec] = specialty_counts.get(spec, 0) + 1
    
    metrics = {
        'total_queries': total,
        'successful_queries': successful,
        'failed_queries': total - successful,
        'success_rate': round(successful / total * 100, 2),
        'avg_response_time': round(avg_response_time, 2),
        'avg_sources_per_query': round(avg_sources, 2),
        'specialty_distribution': specialty_counts
    }
    
    return metrics

def save_evaluation_report(results, metrics, filename="evaluation_report.json"):
    report = {
        'evaluation_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'metrics': metrics,
        'detailed_results': results
    }
    
    with open(filename, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}\n")
    
    print("METRICS SUMMARY:")
    print(f"  Total Queries: {metrics['total_queries']}")
    print(f"  Successful: {metrics['successful_queries']}")
    print(f"  Failed: {metrics['failed_queries']}")
    print(f"  Success Rate: {metrics['success_rate']}%")
    print(f"  Avg Response Time: {metrics['avg_response_time']}s")
    print(f"  Avg Sources/Query: {metrics['avg_sources_per_query']}")
    
    print(f"\nTop 5 Medical Specialties:")
    sorted_specs = sorted(metrics['specialty_distribution'].items(), 
                         key=lambda x: x[1], reverse=True)
    for spec, count in sorted_specs[:5]:
        print(f"  - {spec}: {count}")
    
    print(f"\nFull report saved to: {filename}")

if __name__ == "__main__":
    from rag_pipeline import setup_gemini_llm, create_rag_chain
    from create_vector_store import create_embeddings, load_vector_store
    
    api_key = input("Enter your Gemini API key: ")
    
    print("\nLoading system...")
    embeddings = create_embeddings()
    vectorstore = load_vector_store(embeddings)
    llm = setup_gemini_llm(api_key)
    qa_chain = create_rag_chain(vectorstore, llm)
    
    results = evaluate_rag_system(qa_chain, test_queries)
    metrics = calculate_metrics(results)
    save_evaluation_report(results, metrics)