# Policy Compliance Checker (Task 2) — LangChain + Gemini

This repository implements Task 2 of Project 04: a Retrieval-Augmented Generation (RAG)
system that inspects company policies (PDFs) for compliance against a set of rules.

Contents:
- `ingest_pdfs.py`: ingest PDFs, split text, embed using `sentence-transformers`, build FAISS vectorstore.
- `compliance_rules.yaml`: rule definitions (15+ rules).
- `gemini_client.py`: small wrapper to call Google Gemini / Generative API.
- `compliance_checker.py`: retriever + chain that asks Gemini to evaluate compliance.
- `streamlit_app.py`: demo UI using Streamlit.

Setup (local):

1. Create and activate a Python venv (PowerShell):
```
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Set your Gemini API key in environment:
```
$env:GEMINI_API_KEY = 'YOUR_KEY_HERE'
```

3. Place policy PDFs in `data/policies/`, then run ingestion:
```
python ingest_pdfs.py --input_dir data/policies --output_dir vectorstore
```

4. Run the demo:
```
streamlit run streamlit_app.py
```

Notes:
- The embeddings are created locally with `sentence-transformers` to avoid extra costs.
- The Gemini call is performed by `gemini_client.py`. You must supply a valid API key.
- See `evaluation_report_template.md` for guidance on collecting evaluation metrics.

If you want me to run a first ingestion or wire the Gemini key into the demo, tell me and provide the key (or set it in your environment).