# BuktiMCP — Evidence-First MCP Server

**Bukti dulu, baru percaya.** *(Proof first, then trust.)*

Built during **Agent Stack 48** (lablab.ai, 11–13 Dec 2026), Track 02 —
Tools & Toolkits for AI Agents. All project code was written inside the
official 48-hour build window.

## The problem

AI agents answer questions from your documents without showing sources.
You cannot check the answer, so you cannot trust it — and when the
document does not contain the answer, the agent often invents one.

## The solution

BuktiMCP is an MCP server that indexes **your own** documents
(TXT / Markdown / CSV / PDF) and answers **only** with verbatim quotes
from them. Every answer carries:

- the exact quote, source file, and line/page locator;
- a confidence score **computed by code** from the retrieval score —
  never self-reported by a model;
- an **Evidence Gate** verdict (see below);
- a **receipt**: `sha256(question + chunk_ids + answer)` that anyone can
  re-verify in the browser demo. Change one character and verification
  fails.

If there is no evidence, BuktiMCP **refuses** instead of inventing.
Ask *"Berapa harga kopi?"* ("What is the price of coffee?") when no
document mentions coffee, and it refuses — by name: the missing word is
reported back to you.

## The leap: a deterministic Evidence Gate

Most RAG tools ask a model to be trustworthy. BuktiMCP lets **code**
decide trust. After an answer is drafted, plain code checks:

1. every quote appears **verbatim** inside the chunk it cites;
2. every cited chunk ID exists in the index;
3. confidence comes from retrieval math, not model claims;
4. any check fails → the answer is refused by code, not "fixed" by a model;
5. questions about entities/numbers that appear in **no** document
   (coffee, invoice 999, a 50% discount that does not exist) are refused
   before drafting.

Sensitive data (emails, phone numbers, long ID numbers) is redacted
before quotes leave the device.

## Measured, not claimed

`evaluate.py` runs a local, zero-cost benchmark — no paid API:

- **20-question adversarial eval**: 10 answerable, 5 traps (not in the
  documents), 5 adversarial (decoy entity, unseen number, conflicting
  sources, prompt-injection bait).
- Result at first build: **20/20 correct**, answer accuracy 1.00,
  correct-refusal rate 1.00, quote-verbatim rate 1.00,
  retrieval precision@3 1.00, ~0.1 ms average latency.
- Extreme unit checks: empty/huge questions, empty index, receipt
  tampering, redaction, MCP protocol round-trip, cold start < 1 ms.
- Optional `--optuna` tunes the gate thresholds (40 trials, best 20/20);
  `--mlflow` logs the run. LangGraph can wrap the pipeline as a graph
  node (`build_langgraph_pipeline`) when installed.

## Run it

Zero required dependencies — Python 3.10+ standard library only.

```bash
# Web demo (Live Evidence Panel + "Coba Jebol" / try-to-break-it tab)
python3 main.py serve --port 8765 --docs data-contoh
# open http://localhost:8765

# Ask from the CLI
python3 main.py ask "Berapa total faktur nomor 102?"
python3 main.py ask "Berapa harga kopi?"        # -> refused, no evidence

# MCP server over stdio (JSON-RPC) for other agents
python3 main.py mcp --docs data-contoh

# Benchmark
python3 evaluate.py
```

## MCP tools

| Tool | What it does |
|---|---|
| `ask_with_evidence` | Answer only from indexed documents, with quotes, gate verdict, receipt; refuses without evidence |
| `index_document` | Index a document's text under a file name |
| `list_sources` | List indexed sources and chunk count |
| `verify_receipt` | Verify a receipt hash |

## Architecture

```
documents ──> Indexer (verbatim chunks, file + line/page)
          ──> Retriever (TF-IDF over chunks, coverage + score)
          ──> Responder (extractive: the quotes ARE the answer)
          ──> Evidence Gate (deterministic code: verbatim + chunk ID)
          ──> Answer + confidence + sha256 receipt   (or refusal)
```

Sample data (`data-contoh/`): a shop invoice, a price-list CSV, and shop
rules — including the coffee trap: coffee appears in no document, so the
correct behavior is refusal.

## AI disclosure

This project was built with AI assistance (Muse) during the hackathon
window, as disclosed here per event rules. The Evidence Gate, indexer,
retriever, MCP server, demo, and eval are original code in this repo.

## License

MIT
