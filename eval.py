"""
Retrieval evaluation (resume point: "test dataset of 50 queries").

Usage:
    python eval.py your.pdf test_queries.csv

test_queries.csv format (header required):
    question,keyword
    What is the refund policy?,refund
    Who is the author?,John

A query is a HIT if the expected keyword appears in any of the top-k retrieved chunks.
Retrieval accuracy = hits / total queries.
"""
import csv
import sys

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

pdf_path, csv_path = sys.argv[1], sys.argv[2]
K = 4

pages = PyPDFLoader(pdf_path).load()
chunks = RecursiveCharacterTextSplitter(
    chunk_size=800, chunk_overlap=150
).split_documents(pages)
vs = FAISS.from_documents(
    chunks, HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
)

hits, total = 0, 0
with open(csv_path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        total += 1
        retrieved = vs.similarity_search(row["question"], k=K)
        text = " ".join(d.page_content.lower() for d in retrieved)
        ok = row["keyword"].lower() in text
        hits += ok
        print(("HIT  " if ok else "MISS ") + row["question"])

print(f"\nRetrieval accuracy @k={K}: {hits}/{total} = {hits / total:.0%}")
