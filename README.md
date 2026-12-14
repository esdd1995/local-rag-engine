<p align="center">
  <img src="docs/banner.svg" alt="local-rag-engine: ingest, chunk, embed, retrieve, generate" width="100%">
</p>

# local-rag-engine

A retrieval-augmented generation (RAG) engine that runs entirely on your own machine.
Point it at a folder of Word, Excel and PDF files, and ask questions. Answers come
back with numbered citations to the exact file, section and page they came from.
No API keys, no cloud, no documents leaving the laptop.

The chat front end lives in its own repo: **[rag-chat-ui](https://github.com/esdd1995/rag-chat-ui)**.

## Why I built this

I wanted to understand RAG properly, not by gluing a framework together but by
building each stage myself and seeing where it breaks. I started with a script that
could read a PDF, and kept going until I could ask my own documents a question and
trust the answer.

Two things pushed the design. First, everything had to run locally, because the
documents I care about are not ones I'd paste into a chatbot. Second, I didn't want an
assistant that sounds confident when it has nothing to go on. So this engine would
rather say "I don't know" than guess, and every claim it makes points back to the
passage it came from.

## How it works

```mermaid
flowchart LR
    A[".docx / .xlsx / .pdf"] --> B["Document loaders<br/><sub>page / sheet / heading aware</sub>"]
    B --> C["Structure-aware chunking<br/><sub>breadcrumbs + prev/next links</sub>"]
    C --> D["Embeddings<br/><sub>all-MiniLM-L6-v2 (ONNX, CPU)</sub>"]
    D --> E[("ChromaDB<br/><sub>cosine, on disk</sub>")]
    Q(["Question"]) --> F["Retriever<br/><sub>top-k + distance cutoff</sub>"]
    E --> F
    F --> G["Context expansion<br/><sub>same-section neighbours</sub>"]
    G --> H["Grounded prompt<br/><sub>cite [n] or say I don't know</sub>"]
    H --> I["Ollama LLM<br/><sub>temperature 0</sub>"]
    I --> J(["Answer + citations"])
```

| Stage | Technique | Where |
|---|---|---|
| Ingestion | Format-specific loaders: one document per PDF page, per Excel sheet, per Word file with headings kept as Markdown | `document_loaders.py` |
| Chunking | Structure-aware chunking (headings, paragraphs, sentences, rows) instead of fixed windows; contextual breadcrumb on every chunk; linked chunks | `chunking.py` |
| Embeddings | Sentence-transformer `all-MiniLM-L6-v2`, 384 dims | `embeddings.py` |
| Vector store | ChromaDB, persistent, cosine distance, idempotent upserts | `vector_store.py` |
| Retrieval | Dense similarity search, relevance threshold, small-to-big context expansion, merging of overlapping hits and duplicate removal | `retriever.py` |
| Generation | Grounded prompting with inline citations and an explicit refusal path | `prompts.py`, `llm.py` |
| Serving | FastAPI service and a CLI over the same pipeline | `api.py`, `cli.py` |

## Run it

You need Python 3.10+ and [Ollama](https://ollama.com) with at least one model
(`ollama pull llama3.2` is a good start).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"

# ./data ships with a demo handbook for a fictional company, Tallowmere Systems.
# Add or swap in your own .docx / .xlsx / .pdf files, then:
rag-engine ingest                 # or: rag-engine ingest C:\path\to\folder
rag-engine ingest --reset         # after deleting or renaming files
rag-engine search "sick leave"    # retrieval only, shows distances, no LLM
rag-engine chat                   # ask questions in the terminal
rag-engine serve                  # HTTP API on :8000 for the chat UI
```

The first ingest downloads the embedding model (about 80 MB). After that it works offline.

### Demo data

`data/` comes with a small HR handbook for **Tallowmere Systems**, a company that
doesn't exist. I wanted documents that look like the real thing (headings, tables,
multi-page PDFs, a spreadsheet with several sheets) without publishing anyone's actual
policies. Seven files: time off and vacation, sick leave, travel and expenses (Word),
remote work, parental leave, code of conduct (PDF), and a workbook with holidays,
leave types and expense limits (Excel).

Questions that show it off:

| Ask | What you should see |
|---|---|
| How many vacation days do I get? | 25, rising with years of service, cited to the vacation policy |
| Do I need a doctor's note when I'm sick? | After 3 consecutive days, plus the 9:00 reporting rule as a second source |
| Can I work from another country? | Up to 20 working days, from the remote work PDF |
| What is the hotel limit in London? | 200 EUR, from both the Word policy and the Excel sheet |
| What is the capital of France? | Nothing passes the threshold, so the model is never asked |

Settings are environment variables (see [`.env.example`](.env.example)); a `.env`
file in the working folder is picked up too. CLI flags `--max-distance` and `--top-k`
override them for one run.

### API

```
GET  /api/health   {"chunks": 412, "embedding_model": "all-MiniLM-L6-v2"}
GET  /api/models   ["llama3.2:latest", ...]
POST /api/ask      {"question": "...", "model": "", "max_distance": 0.6, "top_k": 5}
```

`/api/ask` returns the answer, the model used, the sources it cited (with the
passage text the model actually saw) and the passages it threw away as too far.
`answer` is `null` when nothing was close enough; in that case the LLM is never called.
Interactive docs at `http://localhost:8000/docs`.

## Decisions I'd defend, and ones I'm less sure about

**Chunk by structure, not by character count.** Fixed 500-character windows with
overlap are the default in most tutorials. They cut sentences in half and glue the end
of one section to the start of the next. Here a chunk never crosses a heading, page or
sheet, and starts with a breadcrumb like `[Tallowmere_Sick_Leave_Policy.docx > Doctor's note]`. That
breadcrumb is embedded with the text, so even a short chunk carries its topic.

**No overlap, links instead.** Rather than duplicating text across chunks, each chunk
stores `prev_id` / `next_id`. At query time the retriever pulls in the neighbours of a
hit, but only from the same section. You get the surrounding context without
paying for it in the index. The catch I hit early: two neighbouring chunks often both
match, and their expanded windows are the same passage, so the answer cited `[1]` and
`[2]` for identical text. Overlapping windows are now merged into one source, and text
already used by an earlier source (a footer repeated on every page, say) is dropped.

**A distance cutoff, because top-k always returns k.** Ask a vector store about the
capital of France and it will still hand back the five least-bad chunks. The cutoff
(cosine distance 0.6 by default) drops those, and if nothing survives, the model is not
asked at all. This one change removed most of the "confidently wrong" answers I saw.
The flip side: 0.6 is tuned for `all-MiniLM-L6-v2` on my documents. Yours may need 0.5
or 0.7. `rag-engine search` prints the distances so you can see where the line should be.

**Plain HTTP to Ollama.** No SDK, no LangChain. `llm.py` is about 80 lines and you can
read exactly what goes over the wire. The cost is that swapping in another provider
means writing another small client, which I think is a fair trade for a learning project.

**What it doesn't do (yet):** PDFs are chunked per page, not per heading, so a page
that covers three topics becomes one blurry chunk. In the demo data, *"How long is
partner leave?"* misses the parental leave PDF for exactly that reason. No OCR, so
scanned PDFs come back empty. No hybrid
(BM25 + vector) search, so exact codes and IDs can be missed. No re-ranker. No
conversation memory: every question is answered on its own. The small embedding model
is fast but English-centric.

## Project layout

```
src/rag_engine/
  config.py            settings from env / .env
  document_loaders.py  .docx .xlsx .pdf -> Document(text, metadata)
  chunking.py          structure-aware, linked chunks
  embeddings.py        the embedding function (swap models here)
  vector_store.py      ChromaDB: open, index, fetch a section
  retriever.py         search with threshold, neighbour expansion, context building
  prompts.py           the grounded system prompt
  llm.py               tiny Ollama client (streaming)
  pipeline.py          retrieve -> maybe generate, shared by CLI and API
  api.py               FastAPI app
  cli.py               rag-engine ingest | search | chat | serve
tests/                 pytest, no network, no model, no database needed
```

## Tests

```bash
pytest
```

The tests build their own tiny .docx, .xlsx and .pdf files in a temp folder and use a
fake vector store and a fake LLM, so they run in a couple of seconds with nothing
installed beyond the Python packages.

## Where it goes next

Hybrid search with BM25, a cross-encoder re-ranker, streaming answers over the API,
and a small evaluation set so changes to chunking or the threshold are measured
instead of eyeballed.

---

<sub>Built one step at a time: loader, then chunker, then the store, then the questions.
If something here is wrong or could be simpler, I'd genuinely like to hear it.</sub>
