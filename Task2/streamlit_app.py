import streamlit as st
import yaml
from pathlib import Path
from compliance_checker import ComplianceChecker


st.set_page_config(page_title="Policy Compliance Checker")
st.title("Policy Compliance Checker — RAG Demo")

st.markdown("Upload policy PDFs to `data/policies/` and run ingestion first (see README).")

rules_file = "compliance_rules.yaml"
with open(rules_file, "r", encoding="utf-8") as f:
    rules = yaml.safe_load(f)["rules"]

selected = st.multiselect("Select rules to evaluate", options=[r["id"] + ": " + r["title"] for r in rules], default=None)

vector_path = st.text_input("Vectorstore path", value="vectorstore/faiss_index")

if st.button("Run Compliance Check"):
    st.info("Running checks — this will call the LLM (Gemini) using your API key in env.")
    try:
        checker = ComplianceChecker(vectorstore_path=vector_path)
    except Exception as e:
        st.error(f"Could not load vectorstore: {e}")
        raise
    # filter rules
    sel_ids = [s.split(":")[0] for s in selected] if selected else None
    to_check = [r for r in rules if (sel_ids is None or r["id"] in sel_ids)]
    with st.spinner("Querying Gemini and analyzing results..."):
        results = checker.check_all(to_check)
    for r in results:
        st.subheader(f"{r.get('rule_id')}: {r.get('rule_title')}")
        st.markdown(f"**Verdict:** {r.get('verdict')}")
        st.markdown("**Evidence:**")
        st.code(r.get('evidence', 'N/A'))
        st.markdown(f"**Remediation:** {r.get('remediation', 'N/A')}")
