import os
import sys

def check_python_version():
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        return False
    print(f"✓ Python version: {sys.version.split()[0]}")
    return True

def check_dataset():
    if os.path.exists("data/mtsamples.csv"):
        print("✓ Dataset found")
        return True
    else:
        print("✗ Dataset not found")
        print("\nPlease download the dataset:")
        print("1. Go to: https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions")
        print("2. Download mtsamples.csv")
        print("3. Create 'data' folder in project root")
        print("4. Place mtsamples.csv in the data folder")
        return False

def create_directories():
    dirs = ['data']
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"✓ Created directory: {d}")
        else:
            print(f"✓ Directory exists: {d}")

def check_dependencies():
    required_imports = {
        "langchain": "langchain",
        "langchain_google_genai": "langchain_google_genai",
        "langchain_community": "langchain_community",
        "faiss-cpu": "faiss",   # <-- FIXED
        "sentence-transformers": "sentence_transformers",  # <-- FIXED
        "streamlit": "streamlit",
        "pandas": "pandas"
    }

    missing = []
    
    for pkg, import_name in required_imports.items():
        try:
            __import__(import_name)
            print(f"✓ {pkg} installed")
        except ImportError:
            print(f"✗ {pkg} not installed")
            missing.append(pkg)

    if missing:
        print("\nInstall missing packages:")
        print("pip install -r requirements.txt")
        return False
    
    return True

def main():
    print("=" * 60)
    print("MEDICAL RAG QA SYSTEM - SETUP CHECK")
    print("=" * 60)
    print()
    
    print("Checking Python version...")
    if not check_python_version():
        return
    print()
    
    print("Creating directories...")
    create_directories()
    print()
    
    print("Checking dataset...")
    dataset_ok = check_dataset()
    print()
    
    print("Checking dependencies...")
    deps_ok = check_dependencies()
    print()
    
    print("=" * 60)
    if dataset_ok and deps_ok:
        print("✓ ALL CHECKS PASSED")
        print("=" * 60)
        print("\nYou're ready to run the system!")
        print("\nNext steps:")
        print("1. Get Gemini API key from: https://makersuite.google.com/app/apikey")
        print("2. Run: python main.py")
    else:
        print("✗ SETUP INCOMPLETE")
        print("=" * 60)
        print("\nPlease fix the issues above and run setup.py again")

if __name__ == "__main__":
    main()