import pandas as pd
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def load_and_preprocess_data(csv_path):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print(f"Total records: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    
    df = df.dropna(subset=['transcription'])
    df = df[df['transcription'].str.len() > 50]
    
    print(f"Records after filtering: {len(df)}")
    
    documents = []
    for idx, row in df.iterrows():
        transcription = clean_text(row['transcription'])
        description = clean_text(row.get('description', ''))
        medical_specialty = clean_text(row.get('medical_specialty', 'General'))
        
        content = f"Medical Specialty: {medical_specialty}\n\n"
        if description:
            content += f"Description: {description}\n\n"
        content += f"Transcription: {transcription}"
        
        metadata = {
            'source': f'record_{idx}',
            'medical_specialty': medical_specialty,
            'description': description[:100] if description else ''
        }
        
        doc = Document(page_content=content, metadata=metadata)
        documents.append(doc)
    
    return documents

def chunk_documents(documents, chunk_size=800, chunk_overlap=200):
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from {len(documents)} documents")
    
    return chunks

if __name__ == "__main__":
    csv_path = "data/mtsamples.csv"
    
    docs = load_and_preprocess_data(csv_path)
    chunks = chunk_documents(docs)
    
    print(f"\nSample chunk:")
    print(chunks[0].page_content[:300])
    print(f"\nMetadata: {chunks[0].metadata}")