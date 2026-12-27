# Research Paper Q&A Assistant (RAG)

![tests](https://github.com/AnushChandak/research-paper-qa/actions/workflows/tests.yml/badge.svg) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

Upload research papers as PDFs and ask questions about them. The assistant finds the most relevant passages and answers **only from those passages**, with the source file and page number cited.

It also includes an **evaluation harness** that compares chunk sizes and retrieval methods using Hit@k and MRR, so design choices are backed by numbers rather than guesses.

## How it works

```mermaid
flowchart LR
    A[PDF papers] --> B[Parse and clean text]
    B --> C[Overlapping page-aware chunks]
    C --> D1[BM25 index]
    C --> D2[Embeddings + FAISS index]
    Q[Question] --> D1
    Q --> D2
    D1 --> F[Reciprocal rank fusion]
    D2 --> F
    F --> G[Top-k passages]
    G --> H[LLM answer with citations]
```

1. **Ingest:** `pypdf` extracts text page by page. Chunks are word-based with overlap and never cross a page, so every citation points to one page.
2. **Retrieve:** four options: TF-IDF, BM25 (keyword), dense (sentence-transformer embeddings in a FAISS index) and hybrid (BM25 + dense merged with reciprocal rank fusion).
3. **Generate:** the top passages go to Claude with a prompt that restricts it to the provided excerpts and requires citations. With no API key the app falls back to an extractive answer (the best-matching sentences), so it still works offline.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/AnushChandak/research-paper-qa.git
cd research-paper-qa
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # optional: add ANTHROPIC_API_KEY for LLM answers
export ANTHROPIC_API_KEY=... # Windows (PowerShell): $env:ANTHROPIC_API_KEY="..."

streamlit run app.py        # upload PDFs in the sidebar and click "Build index"
```

Command line:

```bash
python ask.py "Which dataset was used for training?" --papers papers --retriever hybrid
```

The first dense or hybrid run downloads the `all-MiniLM-L6-v2` embedding model (about 90 MB).

## Evaluation

Retrieval quality is measured on a question set you write yourself.

1. Put 2 to 5 papers in `papers/`.
2. Copy `eval/questions.example.json` to `eval/questions.json` and write 25 to 40 questions. For each, give the `source` file and a short `evidence` phrase (4 to 10 words) copied from the passage that answers it.
   Use `python -m rag_assistant.ingest papers/x.pdf --page 3` to see the extracted text and copy the phrase exactly.
3. Run:

```bash
python -m rag_assistant.evaluate --papers papers --questions eval/questions.json
```

A retrieved chunk counts as correct when it comes from the right paper and contains the evidence phrase. The script reports **Hit@1, Hit@3, Hit@5 and MRR** for every combination of chunk size (100, 200, 400 words) and retriever, and saves `results/results.csv` and `results/results.md`.

### Results

> Paste your own table from `results/results.md` here after running the evaluation, and write two or three sentences on what you found (for example, which retriever and chunk size worked best, and where each one failed).

## Project structure

```
app.py                  Streamlit interface
ask.py                  command-line question answering
rag_assistant/
  ingest.py             PDF parsing and chunking
  retriever.py          TF-IDF, BM25, dense (FAISS) and hybrid retrievers
  generator.py          prompt building, Claude call, extractive fallback
  pipeline.py           ties everything together
  evaluate.py           Hit@k / MRR evaluation harness
LICENSE, .github/       MIT license and automated test workflow
tests/                  pytest suite (chunking, retrievers, FAISS, evaluation, PDF end to end)
eval/                   question set for evaluation
papers/                 put your PDFs here (not committed)
```

Run the tests with `python -m pytest -q`.

## Limitations

- PDF text extraction is imperfect for tables, equations and two-column layouts.
- Scanned PDFs without a text layer need OCR first, which is not included.
- The evaluation checks retrieval, not the quality of the final written answer.
- LLM answers can still be wrong even with good passages, so check the cited pages.

## Ideas for next steps

- Add a re-ranker (cross-encoder) after retrieval and compare it using the evaluation harness.
- Add an answer-faithfulness check that flags sentences not supported by the retrieved passages.
- Add OCR for scanned papers and better table handling.

## License

MIT. See [LICENSE](LICENSE).
