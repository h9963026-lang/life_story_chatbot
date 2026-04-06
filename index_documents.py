"""
index_documents.py
Scans SourceDocument/ for .txt files, tags metadata by filename,
splits into chunks, and stores embeddings in ChromaDB.
"""

import os
import shutil
import glob

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


SOURCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SourceDocument")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def classify_file(filename: str) -> str:
    """Return metadata type based on filename."""
    if "memoir_sample" in filename:
        return "memoir"
    return "interview"


def load_documents(source_dir: str):
    """Load all .txt files from source_dir and attach metadata."""
    txt_files = sorted(glob.glob(os.path.join(source_dir, "*.txt")))
    if not txt_files:
        print(f"No .txt files found in {source_dir}")
        return []

    all_docs = []
    for filepath in txt_files:
        basename = os.path.basename(filepath)
        doc_type = classify_file(basename)
        loader = TextLoader(filepath, encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.metadata["type"] = doc_type
            doc.metadata["source_file"] = basename
        all_docs.extend(docs)
        print(f"  Loaded: {basename}  (type={doc_type})")

    return all_docs


def main():
    # Clear old vector store
    if os.path.exists(CHROMA_DIR):
        print(f"Removing old ChromaDB at {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR)

    # Load documents
    print(f"\nScanning {os.path.abspath(SOURCE_DIR)} for .txt files...")
    documents = load_documents(SOURCE_DIR)
    if not documents:
        print("No documents to index. Exiting.")
        return

    total_docs = len(documents)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    total_chunks = len(chunks)

    # Count by type
    type_counts = {}
    for chunk in chunks:
        doc_type = chunk.metadata.get("type", "unknown")
        type_counts[doc_type] = type_counts.get(doc_type, 0) + 1

    # Build embeddings and store
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("Building ChromaDB vector store...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )

    # Print statistics
    print("\n--- Indexing Statistics ---")
    print(f"Total source documents: {total_docs}")
    print(f"Total chunks:           {total_chunks}")
    for doc_type, count in sorted(type_counts.items()):
        print(f"  type={doc_type:12s}  chunks={count}")
    print(f"ChromaDB stored at:     {os.path.abspath(CHROMA_DIR)}")
    print("Done.")


if __name__ == "__main__":
    main()
