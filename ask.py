"""Ask a question from the command line:  python ask.py "your question" --papers papers"""
import argparse

from rag_assistant.pipeline import RAGPipeline

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--papers", default="papers")
ap.add_argument("--retriever", default="hybrid", choices=["tfidf", "bm25", "dense", "hybrid"])
ap.add_argument("--chunk-size", type=int, default=200)
ap.add_argument("-k", type=int, default=4)
a = ap.parse_args()

pipe = RAGPipeline.from_folder(a.papers, a.chunk_size, int(a.chunk_size * 0.2), retriever=a.retriever, k=a.k)
res = pipe.ask(a.question)
print(f"\nAnswer ({res['mode']}):\n{res['answer']}\n\nSources: {', '.join(res['citations'])}")
