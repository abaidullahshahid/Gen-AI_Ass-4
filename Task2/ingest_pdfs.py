import os
import argparse
from pathlib import Path
from pdfminer.high_level import extract_text
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def extract_text_from_pdf(path: Path) -> str:
    return extract_text(str(path))


def ingest(input_dir: str, output_dir: str, model_name: str = "all-MiniLM-L6-v2"):
    input_dir = Path(input_dir)
    docs = []
    metadatas = []
    for p in input_dir.glob("**/*.pdf"):
        try:
            text = extract_text_from_pdf(p)
        except Exception as e:
            print(f"Skipping {p}: {e}")
            continue
        if not text or len(text.strip()) == 0:
            continue
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_text(text)
        for i, c in enumerate(chunks):
            docs.append(c)
            metadatas.append({"source": str(p), "chunk": i})

    if not docs:
        print("No documents found to ingest.")
        return

    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    os.makedirs(output_dir, exist_ok=True)
    faiss_index = FAISS.from_texts(texts=docs, embedding=embeddings, metadatas=metadatas)
    faiss_index.save_local(output_dir)
    print(f"Saved FAISS vectorstore to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="data/policies")
    parser.add_argument("--output_dir", default="vectorstore/faiss_index")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    args = parser.parse_args()
    ingest(args.input_dir, args.output_dir, args.model)


if __name__ == "__main__":
    main()
