# RAG – Medical Symptom Assistant

A small **Retrieval-Augmented Generation (RAG)** project. It reads `symptoms.pdf`, splits it into chunks, stores their embeddings in a local Chroma database, and answers questions using **only** the text found in the PDF.

## How it works

1. **Read** – `pypdf` reads the PDF, one `Document` per page (with source and page number).
2. **Chunk** – `RecursiveCharacterTextSplitter` splits the pages into chunks of 110 tokens with 10 tokens overlap.
3. **Embed** – `sentence-transformers/all-MiniLM-L6-v2` turns every chunk into a 384-dimensional vector.
4. **Store** – the vectors are saved in Chroma (`./chroma`), using cosine distance. Every chunk gets an MD5 id, so running the script again does not create duplicates.
5. **Retrieve** – for each question, the 3 closest chunks are found.
6. **Generate** – the chunks are sent as sources to `openai/gpt-oss-20b` on Groq, which answers only from them and cites `[Source N]`.

## Files

| File | What it does |
|------|--------------|
| `rag.py` | The full RAG app: ask questions, get answers from the PDF |
| `rag_steps.py` | The course steps one by one, printing what happens inside (pages, chunks, stored data, retrieved chunks) |
| `caculate_token.py` | Snippet for counting the tokens of the PDF pages |
| `symptoms.pdf` | The source document |

## Setup

You need Python 3.14 and pipenv.

```bash
py -m pipenv install
cp .env.example .env   # then put your Groq key in .env
```

`.env`:
```
GROQ_API_KEY=your_groq_api_key
```

## Run

```bash
py -m pipenv run python rag.py        # the RAG app
py -m pipenv run python rag_steps.py  # see each step
```

Type a question, or `q` to quit. The first run downloads the embedding model and builds the `chroma/` folder.

## Notes

- `Ignoring wrong pointing object` warnings come from `pypdf` and are harmless.
- The score from Chroma is a **distance**: smaller means more similar.
- This is a learning project, not medical advice.
