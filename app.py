import streamlit as st
import os
from create_vector_store import create_embeddings, load_vector_store
from rag_pipeline import setup_gemini_llm, create_rag_chain

st.set_page_config(page_title="Medical RAG QA System", page_icon="🏥", layout="wide")

@st.cache_resource
def load_rag_system(api_key):
    embeddings = create_embeddings()
    vectorstore = load_vector_store(embeddings, load_path="medical_faiss_index")
    llm = setup_gemini_llm(api_key, temperature=0.3)
    qa_chain = create_rag_chain(vectorstore, llm)
    return qa_chain

def main():
    st.title("🏥 Medical RAG QA System")
    st.markdown("Ask medical questions and get evidence-based answers from clinical transcriptions")
    
    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input("Enter Gemini API Key", type="password")
        
        st.markdown("---")
        st.markdown("### About")
        st.info("This system uses RAG to answer medical questions based on clinical transcription data.")
        
        st.markdown("### Sample Questions")
        st.markdown("""
        - What are symptoms of diabetes?
        - How is hypertension treated?
        - What causes chest pain?
        - What is the procedure for appendectomy?
        """)
    
    if not api_key:
        st.warning("Please enter your Gemini API key in the sidebar to continue.")
        return
    
    try:
        if 'qa_chain' not in st.session_state:
            with st.spinner("Loading RAG system..."):
                st.session_state.qa_chain = load_rag_system(api_key)
            st.success("RAG system loaded successfully!")
        
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("View Sources"):
                        for i, source in enumerate(message["sources"], 1):
                            specialty = source.metadata.get('medical_specialty', 'Unknown')
                            st.markdown(f"**Source {i} - {specialty}**")
                            st.text(source.page_content[:300] + "...")
                            st.markdown("---")
        
        user_question = st.chat_input("Ask a medical question...")
        
        if user_question:
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)
            
            with st.chat_message("assistant"):
                with st.spinner("Searching medical records..."):
                    result = st.session_state.qa_chain.invoke({"query": user_question})
                    answer = result['result']
                    sources = result['source_documents']
                    
                    st.markdown(answer)
                    
                    with st.expander("View Sources"):
                        for i, source in enumerate(sources, 1):
                            specialty = source.metadata.get('medical_specialty', 'Unknown')
                            st.markdown(f"**Source {i} - {specialty}**")
                            st.text(source.page_content[:300] + "...")
                            st.markdown("---")
                    
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
        
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
            
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Make sure the FAISS index is in the correct location.")

if __name__ == "__main__":
    main()