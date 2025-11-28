import os
from typing import List, Dict
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from gemini_client import GeminiClient


class ComplianceChecker:
    def __init__(self, vectorstore_path: str = "vectorstore/faiss_index", model_name: str = "all-MiniLM-L6-v2"):
        if not os.path.exists(vectorstore_path):
            raise FileNotFoundError(f"Vectorstore not found at {vectorstore_path}. Run `ingest_pdfs.py` first.")
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.store = FAISS.load_local(vectorstore_path, self.embeddings, allow_dangerous_deserialization=True)
        self.retriever = self.store.as_retriever(search_kwargs={"k": 4})
        self.gemini = GeminiClient()

    def check_rule(self, rule: Dict, top_k: int = 4) -> Dict:
        """Run one rule check. Returns dict with verdict, evidence and remediation."""
        rule_text = rule.get("description") or rule.get("title")
        # retrieve
        docs = self.retriever.get_relevant_documents(rule_text)
        contexts = "\n---\n".join([f"Source: {d.metadata.get('source')} (chunk {d.metadata.get('chunk')})\n{d.page_content}" for d in docs])

        prompt = f"You are a compliance analyst. Given the following company policy excerpts and a rule, answer whether the rule is satisfied. Be concise and provide: 1) Verdict (Compliant / Non-compliant / Partially compliant), 2) Short evidence citations (source + chunk), and 3) Suggested remediation steps if non-compliant.\n\nRULE:\n{rule.get('id')}: {rule.get('title')}\n{rule_text}\n\nCONTEXTS:\n{contexts}\n\nAnswer in JSON with keys: verdict, evidence, remediation."

        resp_text = self.gemini.generate_text(prompt, temperature=0.0, max_output_tokens=400)
        # Try to extract JSON from response
        try:
            import re, json
            jmatch = re.search(r"\{.*\}", resp_text, re.S)
            if jmatch:
                return json.loads(jmatch.group(0))
        except Exception:
            pass
        # fallback: return raw text
        return {"verdict": "unknown", "evidence": resp_text, "remediation": "See response above."}

    def check_all(self, rules: List[Dict]) -> List[Dict]:
        results = []
        for r in rules:
            res = self.check_rule(r)
            res["rule_id"] = r.get("id")
            res["rule_title"] = r.get("title")
            results.append(res)
        return results


if __name__ == "__main__":
    import yaml
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--vectorstore", default="vectorstore/faiss_index")
    parser.add_argument("--rules", default="compliance_rules.yaml")
    args = parser.parse_args()

    with open(args.rules, "r", encoding="utf-8") as f:
        rules = yaml.safe_load(f)["rules"]

    checker = ComplianceChecker(vectorstore_path=args.vectorstore)
    out = checker.check_all(rules)
    import json
    print(json.dumps(out, indent=2))
