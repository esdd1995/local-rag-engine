"""Command line:  rag-engine ingest | search | chat | serve

    rag-engine ingest [FOLDER] [--reset]  load, chunk, embed and store (default: $RAG_DOCS_DIR)
    rag-engine search "question"      show what retrieval finds, no LLM involved
    rag-engine chat [--model NAME]    interactive Q&A in the terminal
    rag-engine serve [--port 8000]    start the HTTP API for the chat UI
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from .config import Settings, get_settings
from .document_loaders import load_directory
from .llm import LLMError, OllamaClient
from .pipeline import answer_question
from .retriever import merge_hits, search
from .vector_store import index_documents, open_collection, reset_collection


def cmd_ingest(cfg: Settings, args) -> None:
    folder = Path(args.folder) if args.folder else cfg.docs_dir
    if not folder.is_dir():
        sys.exit(f"No such folder: {folder}. Put your .docx/.xlsx/.pdf files there.")
    documents = load_directory(folder)
    collection = open_collection(cfg)
    if args.reset:
        reset_collection(collection)
        print("Cleared the index.")
    stored = index_documents(collection, documents, cfg.chunk_size)
    print(f"Loaded {len(documents)} document part(s) from {folder}")
    print(f"Indexed {stored} chunk(s). The collection now holds {collection.count()}.")


def cmd_search(cfg: Settings, args) -> None:
    collection = open_collection(cfg)
    relevant, rejected = search(collection, args.query, cfg.top_k, cfg.max_distance)
    for rank, source in enumerate(merge_hits(collection, relevant), start=1):
        hit_ids = {h.id for h in source.hits}
        print(f"\n#{rank}  {source.location}  distance={source.distance:.3f}"
              + (f"  ({len(source.hits)} hits merged)" if len(source.hits) > 1 else ""))
        for id_, text in source.chunks:
            marker = ">>" if id_ in hit_ids else "  "         # >> = an actual hit, else a neighbour
            for line in text.split("\n"):
                print(f"   {marker} {line}")
    for hit in rejected:
        print(f"\n -  too far: {hit.location}  distance={hit.distance:.3f}")
    if not relevant:
        print(f"\nNothing within max distance {cfg.max_distance}.")


def cmd_chat(cfg: Settings, args) -> None:
    client = OllamaClient(cfg.ollama_url)
    try:
        model = client.resolve_model(args.model or cfg.model)
    except LLMError as error:
        sys.exit(str(error))
    collection = open_collection(cfg)
    if collection.count() == 0:
        sys.exit("The index is empty. Run: rag-engine ingest")

    print(f"Model: {model}  |  {collection.count()} chunks  |  max distance {cfg.max_distance}")
    print("Ask about your documents. Empty line or 'quit' to stop.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("", "quit", "exit", "q"):
            break
        try:
            answer = answer_question(
                collection, question, model, client.chat, top_k=cfg.top_k,
                max_distance=cfg.max_distance, on_token=lambda t: print(t, end="", flush=True),
            )
        except LLMError as error:
            print(f"\n{error}")
            continue
        if answer.text is None:
            print("Nothing in your documents is close enough, so the model was not asked.")
            if answer.rejected:
                closest = answer.rejected[0]
                print(f"Closest: {closest.location} (distance {closest.distance:.3f})")
            continue
        print("\n\nSources:")
        for number, source in enumerate(answer.sources, start=1):
            print(f"  [{number}] {source.location}  (distance {source.distance:.3f})")


def cmd_serve(cfg: Settings, args) -> None:
    import uvicorn
    uvicorn.run("rag_engine.api:app", host=args.host, port=args.port, reload=args.reload)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="rag-engine", description="Local RAG over your documents.")
    parser.add_argument("--max-distance", type=float, help="cosine distance cutoff (default 0.6)")
    parser.add_argument("--top-k", type=int, help="chunks to retrieve before filtering (default 5)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index a folder of documents")
    p.add_argument("folder", nargs="?")
    p.add_argument("--reset", action="store_true",
                   help="empty the index first (use after deleting or renaming files)")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("search", help="retrieval only, no LLM")
    p.add_argument("query")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("chat", help="ask questions in the terminal")
    p.add_argument("--model", default="")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    cfg = get_settings()
    overrides = {k: v for k, v in {"max_distance": args.max_distance, "top_k": args.top_k}.items()
                 if v is not None}
    args.func(replace(cfg, **overrides), args)


if __name__ == "__main__":
    main()
