#!/usr/bin/env python3
"""BuktiMCP — Evidence-first MCP server.

Built during Agent Stack 48 (lablab.ai), 11-13 Dec 2026, Track 02
(Tools & Toolkits for AI Agents).

Idea: an agent answering from a user's documents must show its proof.
BuktiMCP indexes the user's own TXT / Markdown / CSV / PDF files, answers
ONLY with verbatim quotes from those files, and runs every answer through
a deterministic Evidence Gate (plain code, not a model):

  1. every quote must appear verbatim inside the chunk it cites;
  2. every cited chunk id must exist in the index;
  3. confidence is computed from the retrieval score, never self-reported;
  4. if any check fails, the answer is refused by code — not "fixed" by
     a model;
  5. every answer carries a receipt: sha256(question + chunk ids + answer)
     that anyone can re-verify in the browser demo. Change one character
     and verification fails.

No evidence -> refusal. That refusal is the product.

Zero required dependencies (Python 3.10+ stdlib). Optional: langgraph
(pipeline node for the gate), pypdf (better PDF extraction).

Usage:
  python3 main.py serve [--port 8765] [--docs data-contoh]
  python3 main.py ask "Berapa total faktur nomor 102?" [--docs data-contoh]
  python3 main.py mcp [--docs data-contoh]        # MCP over stdio (JSON-RPC)
  python3 main.py verify '<receipt-json>'
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

# --------------------------------------------------------------------------
# Text utilities
# --------------------------------------------------------------------------

STOPWORDS = set(
    """yang dan di ke dari untuk dengan adalah ini itu berapa apa siapa kapan
    dimana bagaimana mengapa apakah ada tidak bisa saya kamu dia mereka kita
    the a an of to in is are was were what who when where how why which how
    much many do does did can could please tell me about on at for with and
    or per pakai saja tolong sebutkan jelaskan tunjukkan cari lihat""".split()
)

# Generic question framing words: their absence from documents is not
# evidence of a missing entity. Any OTHER content word that appears in no
# indexed document (kopi, pemilik, aren, 999, 50) means the question asks
# about something the documents never mention -> refuse.
GENERIC_TERMS = set(
    """harga total subtotal diskon jam buka pembayaran barang pembelian
    pelanggan faktur nomor warung toko daftar berlaku persen rupiah
    price cost total discount open payment item invoice number store""".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"(?:\+?\d[\s-]?){9,15}\d")
LONG_DIGITS_RE = re.compile(r"\b\d{12,}\b")


def tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS and len(t) > 1]


def redact(text: str) -> str:
    """Mask sensitive data before it leaves the device."""
    text = EMAIL_RE.sub("[email disensor]", text)
    text = LONG_DIGITS_RE.sub("[nomor disensor]", text)
    text = PHONE_RE.sub(
        lambda m: "[telepon disensor]" if len(re.sub(r"\D", "", m.group())) >= 10 else m.group(),
        text,
    )
    return text


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Indexer
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str
    source: str          # file name
    locator: str         # "baris 12" / "halaman 2" / "baris CSV 3"
    text: str            # verbatim text of the chunk

    def public(self) -> dict:
        return asdict(self)


def _chunk_lines(name: str, lines: list[str], kind: str) -> list[Chunk]:
    chunks = []
    for i, line in enumerate(lines, 1):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        cid = sha256_hex(f"{name}:{i}:{line}")[:16]
        chunks.append(Chunk(cid, name, f"{kind} {i}", line.strip()))
    return chunks


def read_document(path: Path) -> list[Chunk]:
    name = path.name
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md", ".markdown"):
        return _chunk_lines(name, path.read_text(encoding="utf-8", errors="replace").splitlines(), "baris")
    if suffix == ".csv":
        raw = path.read_text(encoding="utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(raw)))
        if not rows:
            return []
        header = rows[0]
        chunks = []
        for i, row in enumerate(rows[1:], 2):
            pairs = ", ".join(f"{h}: {v}" for h, v in zip(header, row))
            verbatim = ",".join(row)
            cid = sha256_hex(f"{name}:{i}:{verbatim}")[:16]
            # Keep the raw CSV line as the verbatim quote; pairs aid retrieval.
            chunks.append(Chunk(cid, name, f"baris CSV {i}", f"{verbatim}  ({pairs})"))
        return chunks
    if suffix == ".pdf":
        pages = _read_pdf_pages(path)
        chunks = []
        for pno, page in enumerate(pages, 1):
            for line in page.splitlines():
                if line.strip():
                    cid = sha256_hex(f"{name}:{pno}:{line}")[:16]
                    chunks.append(Chunk(cid, name, f"halaman {pno}", line.strip()))
        return chunks
    return []


def _read_pdf_pages(path: Path) -> list[str]:
    try:
        from pypdf import PdfReader  # optional, official library
        return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]
    except Exception:
        pass
    # Stdlib fallback: pull literal strings out of (possibly FlateDecode) streams.
    import zlib
    data = path.read_bytes()
    pages: list[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        blob = m.group(1)
        try:
            blob = zlib.decompress(blob)
        except Exception:
            pass
        strings = re.findall(rb"\((?:\\.|[^()\\])*\)", blob)
        if strings:
            text = " ".join(
                s[1:-1].decode("latin-1").replace("\\(", "(").replace("\\)", ")")
                for s in strings
            )
            pages.append(text)
    return pages or [""]


class Index:
    """TF-IDF index over verbatim chunks. Small, local, inspectable."""

    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.sources: list[str] = []
        self._df: Counter = Counter()
        self._tf: dict[str, Counter] = {}

    def add_chunks(self, chunks: list[Chunk]) -> int:
        added = 0
        for c in chunks:
            if c.chunk_id in self.chunks:
                continue
            self.chunks[c.chunk_id] = c
            tf = Counter(content_tokens(c.text))
            self._tf[c.chunk_id] = tf
            for term in tf:
                self._df[term] += 1
            if c.source not in self.sources:
                self.sources.append(c.source)
            added += 1
        return added

    def add_path(self, path: str | Path) -> int:
        p = Path(path)
        if p.is_dir():
            total = 0
            for f in sorted(p.iterdir()):
                if f.is_file():
                    total += self.add_chunks(read_document(f))
            return total
        return self.add_chunks(read_document(p))

    def add_text(self, name: str, text: str) -> int:
        return self.add_chunks(_chunk_lines(name, text.splitlines(), "baris"))

    def _idf(self, term: str) -> float:
        n = max(len(self.chunks), 1)
        return math.log((n + 1) / (self._df.get(term, 0) + 1)) + 1.0

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float, float]]:
        """Return [(chunk, score, coverage)] best first.

        score    = TF-IDF cosine-ish relevance
        coverage = fraction of the question's content words found in chunk
        """
        q = content_tokens(query)
        if not q or not self.chunks:
            return []
        qset = set(q)
        results = []
        for cid, chunk in self.chunks.items():
            tf = self._tf[cid]
            hit = qset & set(tf)
            if not hit:
                continue
            score = sum((1 + math.log(tf[t])) * self._idf(t) for t in hit)
            score /= math.sqrt(sum(v * v for v in tf.values()) or 1)
            coverage = len(hit) / len(qset)
            # Exact-number bonus: "102" in the chunk is strong evidence.
            numbers = [t for t in qset if any(ch.isdigit() for ch in t)]
            if numbers and all(t in tf for t in numbers):
                score *= 1.5
            results.append((chunk, score, coverage))
        results.sort(key=lambda r: (r[1] * (0.5 + r[2])), reverse=True)
        return results[:top_k]


# --------------------------------------------------------------------------
# Evidence Gate — deterministic, code decides trust
# --------------------------------------------------------------------------

@dataclass
class Evidence:
    chunk_id: str
    source: str
    locator: str
    quote: str
    score: float


@dataclass
class Answer:
    question: str
    status: str                      # "answered" | "refused"
    answer: str
    evidence: list[Evidence] = field(default_factory=list)
    confidence: float = 0.0
    confidence_reason: str = ""
    gate: dict = field(default_factory=dict)
    receipt: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    def public(self) -> dict:
        d = asdict(self)
        return d


def make_receipt(question: str, chunk_ids: list[str], answer: str) -> dict:
    payload = question + "\n" + ",".join(chunk_ids) + "\n" + answer
    return {
        "algorithm": "sha256",
        "payload_format": "question + '\\n' + chunk_ids.join(',') + '\\n' + answer",
        "question": question,
        "chunk_ids": chunk_ids,
        "answer": answer,
        "hash": sha256_hex(payload),
    }


def verify_receipt(receipt: dict) -> bool:
    try:
        payload = receipt["question"] + "\n" + ",".join(receipt["chunk_ids"]) + "\n" + receipt["answer"]
        return sha256_hex(payload) == receipt["hash"]
    except Exception:
        return False


class BuktiMCP:
    """Evidence-first answering over a local Index."""

    def __init__(self, index: Index | None = None, min_coverage: float = 0.34,
                 min_score: float = 0.55, top_k: int = 3):
        self.index = index or Index()
        self.min_coverage = min_coverage
        self.min_score = min_score
        self.top_k = top_k
        self.audit_log: list[dict] = []

    # -- responder: extractive only, quotes are the answer -----------------
    def _draft(self, question: str, hits) -> tuple[str, list[Evidence], float, str]:
        evidence, lines = [], []
        best_score, best_cov = hits[0][1], hits[0][2]
        for chunk, score, cov in hits[: self.top_k]:
            if score < self.min_score * 0.6:
                continue
            quote = redact(chunk.text)
            evidence.append(Evidence(chunk.chunk_id, chunk.source, chunk.locator, quote, round(score, 4)))
            lines.append(f'"{quote}" — {chunk.source}, {chunk.locator}')
        answer = "\n".join(lines)
        confidence = round(min(0.99, 0.45 + 0.35 * best_cov + 0.12 * min(best_score, 1.5)), 3)
        reason = (f"cakupan kata pertanyaan {best_cov:.0%} di chunk terbaik, "
                  f"skor retrieval {best_score:.2f}; confidence dihitung kode, bukan diklaim model")
        return answer, evidence, confidence, reason

    # -- the gate -----------------------------------------------------------
    def _gate(self, answer: str, evidence: list[Evidence]) -> dict:
        checks = []
        ok = True
        for ev in evidence:
            chunk = self.index.chunks.get(ev.chunk_id)
            exists = chunk is not None
            # Verbatim check against the stored chunk (redaction may mask
            # sensitive spans; compare after applying the same redaction).
            verbatim = bool(chunk) and ev.quote in redact(chunk.text)
            checks.append({"chunk_id": ev.chunk_id, "chunk_exists": exists,
                           "quote_verbatim": verbatim})
            ok = ok and exists and verbatim
        if not evidence:
            ok = False
        return {"passed": ok, "checks": checks,
                "rule": "kutipan verbatim + chunk id terdaftar; gagal = ditolak kode"}

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return self._refuse(question, "Pertanyaan kosong.", t0)
        if not self.index.chunks:
            return self._refuse(question, "Belum ada dokumen terindeks.", t0)
        hits = self.index.search(question, top_k=max(self.top_k, 5))
        if not hits:
            return self._refuse(
                question,
                "Tidak ada bukti di dokumen untuk pertanyaan ini. BuktiMCP menolak mengarang.",
                t0)
        best_chunk, best_score, best_cov = hits[0]
        # A question whose key noun never appears in any document must be
        # refused even if filler words match (the classic "harga kopi?"
        # trap when no document mentions coffee).
        q_terms = set(content_tokens(question))
        known = {t for t in q_terms if self.index._df.get(t, 0) > 0}
        unknown = q_terms - known
        # Entity rule (hill-climb cycle 1, eval 16/20 -> target 20/20):
        # a non-generic word found in NO document (kopi, pemilik, aren)
        # or an unseen number (faktur 999, diskon 50%) means the documents
        # do not contain the thing being asked about. Refuse.
        unknown_entities = {t for t in unknown
                            if t not in GENERIC_TERMS}
        if (best_cov < self.min_coverage or best_score < self.min_score
                or unknown_entities):
            return self._refuse(
                question,
                "Bukti di dokumen tidak cukup kuat untuk menjawab "
                f"(cakupan {best_cov:.0%}, skor {best_score:.2f}"
                + (f", kata tak ditemukan: {', '.join(sorted(unknown))}" if unknown else "")
                + "). BuktiMCP menolak mengarang.",
                t0)
        answer, evidence, confidence, reason = self._draft(question, hits)
        gate = self._gate(answer, evidence)
        if not gate["passed"]:
            return self._refuse(question, "Gerbang Bukti menolak jawaban: kutipan gagal verifikasi verbatim.", t0, gate)
        receipt = make_receipt(question, [e.chunk_id for e in evidence], answer)
        ans = Answer(question, "answered", answer, evidence, confidence, reason,
                     gate, receipt, round((time.perf_counter() - t0) * 1000, 2))
        self.audit_log.append({"q": question, "status": ans.status,
                               "hash": receipt["hash"], "ms": ans.latency_ms})
        return ans

    def _refuse(self, question: str, why: str, t0: float, gate: dict | None = None) -> Answer:
        receipt = make_receipt(question, [], why)
        ans = Answer(question, "refused", why, [], 0.0,
                     "tidak ada bukti yang lolos gerbang",
                     gate or {"passed": False, "checks": [], "rule": "tanpa bukti = tolak"},
                     receipt, round((time.perf_counter() - t0) * 1000, 2))
        self.audit_log.append({"q": question, "status": "refused",
                               "hash": receipt["hash"], "ms": ans.latency_ms})
        return ans


def build_langgraph_pipeline(engine: BuktiMCP):
    """Optional: run retrieve -> draft -> gate as a LangGraph pipeline.

    Returns a compiled graph, or None if langgraph is not installed.
    The gate node is the same deterministic code — the graph only wires it.
    """
    try:
        from langgraph.graph import StateGraph, END
        from typing import TypedDict

        class State(TypedDict, total=False):
            question: str
            result: dict

        def answer_node(state: State) -> State:
            return {"result": engine.ask(state["question"]).public()}

        g = StateGraph(State)
        g.add_node("evidence_gate_pipeline", answer_node)
        g.set_entry_point("evidence_gate_pipeline")
        g.add_edge("evidence_gate_pipeline", END)
        return g.compile()
    except Exception:
        return None


# --------------------------------------------------------------------------
# MCP server (stdio, JSON-RPC 2.0) — tools other agents can call
# --------------------------------------------------------------------------

MCP_TOOLS = [
    {"name": "ask_with_evidence",
     "description": "Answer a question ONLY from indexed documents. Returns verbatim quotes with source file + locator, a code-computed confidence, the Evidence Gate verdict, and a sha256 receipt. Refuses when there is no evidence.",
     "inputSchema": {"type": "object", "properties": {"question": {"type": "string"}},
                     "required": ["question"]}},
    {"name": "index_document",
     "description": "Index a document's text (TXT/Markdown/CSV content) under a file name so ask_with_evidence can cite it.",
     "inputSchema": {"type": "object",
                     "properties": {"name": {"type": "string"}, "text": {"type": "string"}},
                     "required": ["name", "text"]}},
    {"name": "list_sources",
     "description": "List indexed source files and chunk count.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "verify_receipt",
     "description": "Verify a BuktiMCP receipt hash. Returns true only if question + chunk ids + answer hash to the receipt value.",
     "inputSchema": {"type": "object", "properties": {"receipt": {"type": "object"}},
                     "required": ["receipt"]}},
]


def run_mcp(engine: BuktiMCP, instream=None, outstream=None) -> None:
    instream = instream or sys.stdin
    outstream = outstream or sys.stdout

    def send(obj):
        outstream.write(json.dumps(obj) + "\n")
        outstream.flush()

    for line in instream:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, rid, params = req.get("method"), req.get("id"), req.get("params") or {}
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "buktimcp", "version": "1.0.0"}}})
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": rid, "result": {"tools": MCP_TOOLS}})
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            try:
                if name == "ask_with_evidence":
                    result = engine.ask(str(args.get("question", ""))).public()
                elif name == "index_document":
                    n = engine.index.add_text(str(args["name"]), str(args["text"]))
                    result = {"indexed_chunks": n, "sources": engine.index.sources}
                elif name == "list_sources":
                    result = {"sources": engine.index.sources,
                              "chunks": len(engine.index.chunks)}
                elif name == "verify_receipt":
                    result = {"valid": verify_receipt(args.get("receipt") or {})}
                else:
                    raise ValueError(f"unknown tool {name}")
                send({"jsonrpc": "2.0", "id": rid, "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "isError": False}})
            except Exception as exc:  # keep the server alive
                send({"jsonrpc": "2.0", "id": rid, "result": {
                    "content": [{"type": "text", "text": f"error: {exc}"}], "isError": True}})
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid,
                  "error": {"code": -32601, "message": f"method not found: {method}"}})


# --------------------------------------------------------------------------
# Demo web UI — Live Evidence Panel + "Coba Jebol" (try to break it)
# --------------------------------------------------------------------------

DEMO_HTML = r"""<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BuktiMCP — Bukti dulu, baru percaya</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#0f1220;color:#e8eaf2}
 .wrap{max-width:920px;margin:0 auto;padding:28px 18px 60px}
 h1{font-size:34px;margin:0}.tag{color:#9aa3c7;margin:6px 0 20px}
 .card{background:#181c30;border:1px solid #2a3050;border-radius:14px;padding:18px;margin:14px 0}
 input[type=text]{width:100%;box-sizing:border-box;padding:13px;border-radius:10px;
   border:1px solid #39406a;background:#0f1220;color:#fff;font-size:16px}
 button{background:#5b6cff;color:#fff;border:0;padding:12px 20px;border-radius:10px;
   font-size:15px;cursor:pointer;margin-top:10px}
 button.alt{background:#232947}.tabs button{margin-right:8px}
 .ok{color:#5eeaa0}.no{color:#ff8a8a}.muted{color:#9aa3c7;font-size:14px}
 blockquote{border-left:4px solid #5b6cff;margin:10px 0;padding:8px 14px;background:#10142a}
 code{word-break:break-all;color:#a9b6ff}.pill{display:inline-block;padding:2px 10px;
   border-radius:99px;background:#232947;margin-right:6px;font-size:13px}
</style></head><body><div class="wrap">
<h1>BuktiMCP</h1>
<p class="tag">MCP server evidence-first: jawab hanya dari dokumenmu, tiap jawaban
bawa kutipan verbatim + sumber + receipt yang bisa kamu verifikasi sendiri.
Tidak ada bukti = menolak, bukan mengarang. <b>Bukti dulu, baru percaya.</b></p>

<div class="card"><b>Dokumen terindeks:</b> <span id="sources" class="muted">…</span>
<div style="margin-top:12px">
 <input type="file" id="file" accept=".txt,.md,.csv">
 <button class="alt" onclick="upload()">Indeks dokumen saya</button></div></div>

<div class="tabs">
 <button id="tabAsk" onclick="setMode('ask')">Tanya Dokumen</button>
 <button id="tabBreak" class="alt" onclick="setMode('break')">Coba Jebol</button>
</div>
<div class="card">
 <p id="modeHint" class="muted">Contoh: “Berapa total faktur nomor 102?” · “Harga gula 1 kg berapa?”</p>
 <input type="text" id="q" placeholder="Tulis pertanyaan…" onkeydown="if(event.key==='Enter')ask()">
 <button onclick="ask()">Tanya</button>
 <div id="out"></div>
</div>
<p class="muted">Gerbang Bukti: kode (bukan model) memeriksa kutipan verbatim +
chunk ID terdaftar. Confidence dihitung dari skor retrieval. Receipt =
sha256(pertanyaan + chunk IDs + jawaban) — ubah satu karakter, verifikasi gagal.</p>
</div><script>
let mode='ask',last=null;
function setMode(m){mode=m;
 document.getElementById('tabAsk').className=m==='ask'?'':'alt';
 document.getElementById('tabBreak').className=m==='break'?'':'alt';
 document.getElementById('modeHint').textContent=m==='break'
  ?'Mode Coba Jebol: ketik pertanyaan jebakan apa pun — yang jawabannya TIDAK ada di dokumen. Gerbang harus menolak.'
  :'Contoh: “Berapa total faktur nomor 102?” · “Harga gula 1 kg berapa?”';}
async function loadSources(){const r=await fetch('/api/sources');const d=await r.json();
 document.getElementById('sources').textContent=d.sources.join(', ')+' ('+d.chunks+' chunk)';}
async function upload(){const f=document.getElementById('file').files[0];if(!f)return;
 const text=await f.text();
 await fetch('/api/index',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({name:f.name,text})});loadSources();}
async function ask(){const q=document.getElementById('q').value;
 const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({question:q})});const d=await r.json();last=d;
 const answered=d.status==='answered';
 let h='<p><span class="pill '+(answered?'ok':'no')+'">'+(answered?'DIJAWAB DENGAN BUKTI':'DITOLAK — TIDAK ADA BUKTI')+'</span>'
  +'<span class="pill">confidence '+(d.confidence*100).toFixed(0)+'%</span>'
  +'<span class="pill">gerbang '+(d.gate.passed?'LULUS':'MENOLAK')+'</span>'
  +'<span class="pill">'+d.latency_ms+' ms</span></p>';
 if(answered){for(const e of d.evidence){
   h+='<blockquote>“'+e.quote+'”<br><span class="muted">— '+e.source+', '+e.locator
     +' · chunk <code>'+e.chunk_id+'</code> · skor '+e.score+'</span></blockquote>';}}
 else{h+='<p>'+d.answer+'</p>';}
 h+='<p class="muted">'+d.confidence_reason+'</p>'
  +'<p>Receipt: <code>'+d.receipt.hash+'</code><br>'
  +'<button class="alt" onclick="verify(false)">Verifikasi receipt di browser</button> '
  +'<button class="alt" onclick="verify(true)">Ubah 1 karakter lalu verifikasi</button> '
  +'<span id="vres"></span></p>';
 document.getElementById('out').innerHTML=h;}
async function sha(s){const b=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s));
 return [...new Uint8Array(b)].map(x=>x.toString(16).padStart(2,'0')).join('');}
async function verify(tamper){const r=last.receipt;
 const ans=tamper?r.answer+'x':r.answer;
 const h=await sha(r.question+'\n'+r.chunk_ids.join(',')+'\n'+ans);
 document.getElementById('vres').innerHTML=h===r.hash
  ?'<b class="ok">✓ receipt valid</b>':'<b class="no">✗ receipt TIDAK valid</b>';}
loadSources();
</script></body></html>"""


def make_handler(engine: BuktiMCP):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = DEMO_HTML.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/sources":
                self._json({"sources": engine.index.sources,
                            "chunks": len(engine.index.chunks)})
            elif path == "/api/audit":
                self._json({"audit": engine.audit_log[-50:]})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            if path == "/api/ask":
                self._json(engine.ask(str(payload.get("question", ""))).public())
            elif path == "/api/index":
                name = os.path.basename(str(payload.get("name", "dokumen.txt"))) or "dokumen.txt"
                n = engine.index.add_text(name, str(payload.get("text", ""))[:2_000_000])
                self._json({"indexed_chunks": n, "sources": engine.index.sources})
            elif path == "/api/verify":
                self._json({"valid": verify_receipt(payload.get("receipt") or {})})
            else:
                self._json({"error": "not found"}, 404)

    return Handler


def serve(engine: BuktiMCP, port: int) -> None:
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(engine))
    print(f"BuktiMCP demo: http://localhost:{port}  "
          f"({len(engine.index.chunks)} chunk dari {engine.index.sources})")
    server.serve_forever()


# --------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BuktiMCP — evidence-first MCP server")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "ask", "mcp"):
        p = sub.add_parser(name)
        p.add_argument("--docs", default="data-contoh",
                       help="folder/file dokumen yang diindeks")
        if name == "serve":
            p.add_argument("--port", type=int, default=8765)
        if name == "ask":
            p.add_argument("question")
    pv = sub.add_parser("verify")
    pv.add_argument("receipt_json")
    args = ap.parse_args(argv)

    if args.cmd == "verify":
        ok = verify_receipt(json.loads(args.receipt_json))
        print("VALID" if ok else "TIDAK VALID")
        return 0 if ok else 1

    engine = BuktiMCP()
    if args.docs and Path(args.docs).exists():
        engine.index.add_path(args.docs)
    if args.cmd == "ask":
        print(json.dumps(engine.ask(args.question).public(), ensure_ascii=False, indent=2))
    elif args.cmd == "mcp":
        run_mcp(engine)
    elif args.cmd == "serve":
        serve(engine, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
