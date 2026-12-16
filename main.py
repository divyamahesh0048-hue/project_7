"""
DocPilot AI: ask questions of your documents, with sources you can verify.

A retrieval-augmented generation (RAG) document assistant built with Streamlit and Groq.

Setup
    pip install -r requirements.txt
    streamlit run main.py

Groq API key: .streamlit/secrets.toml -> GROQ_API_KEY = "your-key"
Gemini embeddings are optional: configure GEMINI_API_KEY to enable semantic search.

Data is stored locally in ./marginalia_data (override with MARGINALIA_DATA).
"""
from __future__ import annotations

import hashlib
import html
import io
import ipaddress
import json
import math
import os
import re
import socket
import time
import uuid
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import numpy as np
import streamlit as st

st.set_page_config(page_title="DocPilot AI", page_icon=chr(0x1F4DA), layout="wide", initial_sidebar_state="expanded")

try:
    from google import genai
    from google.genai import types
except ImportError:
    st.error("The google-genai package is not installed. Run: pip install google-genai")
    st.stop()

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("MARGINALIA_DATA", "marginalia_data"))
PROFILE_FILE = DATA_DIR / "profile.json"
LIB_FILE = DATA_DIR / "library.json"
VEC_FILE = DATA_DIR / "vectors.npy"
LEGACY_MEMORY = Path("memory.json")  # file written by the original notebook

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
EMBED_BATCH = 50
DEFAULT_MODEL = "openai/gpt-oss-120b"
MODEL_CHOICES = [DEFAULT_MODEL, "openai/gpt-oss-20b", "Other (type a name)"]
NEW_TITLE = "New conversation"

LENGTH_HINTS = {
    "Concise": "Keep the answer under 150 words.",
    "Balanced": "Give a focused answer in one to three short sections.",
    "Detailed": "Give a thorough, step by step explanation and include a simple example.",
}

STOPWORDS = set(
    "the a an and or of to in on for with is are was were be by as at from that this it its what which who how why "
    "when where do does did can could should would about into than then there their them they you your".split()
)

# --------------------------------------------------------------------------------------
# Design tokens and styles
# Direction: a reading desk. Cool paper, ink blue, and a highlighter yellow reserved for
# the one thing that matters here: the passage an answer was drawn from.
# --------------------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Instrument+Sans:wght@400;500;600&display=swap');
:root{
  --paper:#FFF5F8; --surface:#FFFFFF; --ink:#532A40; --muted:#8A6678; --rule:#EBD0DB;
  --accent:#B63E73; --accent-soft:#FCE6EF; --marker:#F5DF88; --danger:#A3261B; --danger-soft:#FBEAE8;
  --serif:'Newsreader',Georgia,'Times New Roman',serif; --sans:'Instrument Sans',system-ui,-apple-system,'Segoe UI',sans-serif;
}
html,body,.stApp{font-family:var(--sans);color-scheme:light;color:var(--ink);}
.stApp{background:radial-gradient(ellipse at 58% -12%,#FCE7EF 0,transparent 36rem),var(--paper);}
.stApp p,.stApp li,.stApp label,.stApp span,.stApp div{color:inherit;}
[data-testid="stMainMenu"],[data-testid="stAppDeployButton"],[data-testid="stDecoration"],footer{display:none!important;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:none;padding:1.25rem clamp(1rem,2vw,2rem) 5rem;}
[data-testid="stSidebar"]{background:#FCEAF0;border-right:1px solid #E8C8D5;}
[data-testid="stSidebar"] .block-container{padding:1.4rem 1rem 2.3rem;}
:focus-visible{outline:2px solid var(--accent)!important;outline-offset:2px;}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important;animation:none!important;}}
.brand{display:flex;align-items:center;gap:.65rem;font:600 1.5rem/1.1 var(--serif);letter-spacing:-.025em;margin:0;}
.brand:before{content:"DP";display:grid;place-items:center;width:2.3rem;height:2.3rem;border-radius:10px;background:var(--accent);color:#fff;font:600 1rem/1 var(--sans);}
.tagline{color:var(--muted);font-size:.78rem;letter-spacing:.01em;margin:.35rem 0 1rem;padding-left:2.95rem;}
.side-h{font:600 1.08rem/1.2 var(--serif);margin:1.35rem 0 .6rem;}
.workspace-header{display:flex;align-items:center;justify-content:space-between;gap:1rem;background:var(--surface);border:1px solid var(--rule);border-radius:15px;padding:.9rem 1.1rem;margin:.15rem 0 .9rem;box-shadow:0 4px 16px #8E47600A;}
.workspace-title{font:600 1.2rem/1.25 var(--serif);margin:0;color:var(--ink);}
.workspace-subtitle{font-size:.76rem;color:var(--muted);margin:.25rem 0 0;}
.workspace-badges{display:flex;align-items:center;justify-content:flex-end;gap:.4rem;flex-wrap:wrap;}
.workspace-pill{border:1px solid var(--rule);background:#FFF8FA;color:var(--muted);border-radius:999px;padding:.36rem .65rem;font-size:.72rem;white-space:nowrap;}
.workspace-pill.good{background:#F1FAF5;border-color:#CBE5D5;color:#347354;}
.workspace-pill.warn{background:#FFF7E9;border-color:#F0DFC0;color:#9C7330;}
.panel-card{background:var(--surface);border:1px solid var(--rule);border-radius:14px;padding:.9rem;margin:0 0 .8rem;box-shadow:0 4px 16px #8E476008;}
.panel-title{font:600 1rem/1.3 var(--serif);margin:0;color:var(--ink);}
.panel-subtitle{font-size:.75rem;color:var(--muted);margin:.2rem 0 .7rem;}
.document-preview{background:#FFF8FA;border:1px solid #F0D8E1;border-radius:10px;padding:1rem 1.1rem;min-height:22rem;max-height:31rem;overflow:auto;font:400 .94rem/1.68 var(--serif);white-space:pre-wrap;color:var(--ink);}
.document-meta{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.55rem;}
.meta-cell{padding:.65rem .7rem;border:1px solid var(--rule);background:#FFFAFC;border-radius:9px;}
.meta-label{display:block;color:var(--muted);font-size:.66rem;margin-bottom:.22rem;}
.meta-value{display:block;color:var(--ink);font-size:.86rem;font-weight:600;}
.quick-prompt-label{font-size:.78rem;color:var(--muted);margin:.15rem 0 .5rem;}
.chat-surface{background:#FFF9FB;border:1px solid var(--rule);border-radius:13px;padding:.8rem;}
.chat-surface [class*="st-key-user_"]{background:#FCEAF0;border-radius:10px;padding:.65rem .75rem;}
.chat-surface [class*="st-key-assistant_"]{box-shadow:none;border-color:#F0DDE4;padding:.7rem .8rem;}
.convo-head{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;border-bottom:1px solid var(--rule);padding-bottom:.7rem;}
.convo-title{font:500 1.4rem/1.25 var(--serif);margin:0;}
.meta{color:var(--muted);font-size:.84rem;white-space:nowrap;}
sup.cite{display:inline-block;min-width:1.15rem;padding:0 .28rem;margin:0 .1rem;border-radius:4px;background:var(--accent-soft);color:var(--accent);font:600 .72rem/1.3rem var(--sans);text-align:center;position:relative;top:-.3em;}
mark{background:var(--marker);color:var(--ink);padding:0 .12em;border-radius:2px;}
.src{background:var(--surface);border:1px solid var(--rule);border-radius:12px;padding:1rem 1.1rem;margin:.6rem 0;box-shadow:0 2px 10px #8E476008;}
.src.cited{border-color:var(--accent);box-shadow:inset 3px 0 var(--accent),0 2px 10px #8E476008;}
.src-head{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;}
.src-n{min-width:1.3rem;padding:0 .3rem;border-radius:4px;background:var(--accent-soft);color:var(--accent);font:600 .78rem/1.4rem var(--sans);text-align:center;}
.src-name{font-weight:600;font-size:.92rem;}.src-loc{color:var(--muted);font-size:.86rem;}.src-state{margin-left:auto;font-size:.8rem;color:var(--muted);}
.src.cited .src-state{color:var(--accent);font-weight:600;}
.meter{height:3px;background:var(--rule);border-radius:2px;margin:.6rem 0;overflow:hidden;}.meter span{display:block;height:100%;background:var(--accent);}
.src-text{font:400 .98rem/1.62 var(--serif);color:var(--ink);}
.err{background:var(--danger-soft);border:1px solid #E5B7B2;color:var(--danger);border-radius:8px;padding:.8rem 1rem;font:400 .95rem/1.5 var(--sans);max-width:66ch;}
.stButton>button,.stDownloadButton>button{min-height:2.65rem;border:1px solid var(--rule);background:var(--surface);color:var(--ink);border-radius:9px;padding:.45rem .9rem;font-weight:500;transition:transform .16s ease,border-color .16s ease,background .16s ease,box-shadow .16s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);border-color:var(--accent);color:var(--accent);background:var(--surface);box-shadow:0 5px 14px #8E476014;}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:var(--accent);border-color:var(--accent);color:#fff;box-shadow:0 3px 10px #B63E7326;}
.stButton>button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{background:#96345F;color:#fff;}
[class*="st-key-sugg_"] button{justify-content:flex-start;text-align:left;width:100%;}
[data-testid="stExpander"]{border:1px solid var(--rule);border-radius:12px;background:var(--surface);}
[data-testid="stFileUploader"] section{border:1px dashed #E2B9CA;border-radius:13px;background:#FFFAFC;padding:1rem;}
[data-testid="stFileUploader"] section:hover{border-color:var(--accent);background:#FFF1F6;}
[data-testid="stChatInput"]{border:1px solid var(--rule);border-radius:14px;background:var(--surface);}
[data-testid="stChatInput"]:focus-within{border-color:var(--accent);}
[data-testid="stBottom"]>div{background:var(--paper);}
[data-testid="stRadio"]>div{gap:.1rem;}
[data-testid="stRadio"] label{border-radius:9px;padding:.36rem .5rem;transition:background .16s ease,color .16s ease;}
[data-testid="stRadio"] label:hover{background:#F8DDE8;color:var(--accent);}
[data-testid="stAlert"]{border-radius:12px;}
[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stTextInput"] input{border-radius:9px;}
.connection-status{display:flex;align-items:center;gap:.65rem;border:1px solid var(--rule);border-radius:10px;background:var(--surface);padding:.7rem .85rem;margin:.4rem 0;color:var(--muted);font-size:.86rem;line-height:1.4;}
.connection-dot{width:.58rem;height:.58rem;flex:none;border-radius:50%;background:#88939B;}
.connection-status.is-connected{color:#245B4F;border-color:#C9DED7;background:#F4FAF7;}.connection-status.is-connected .connection-dot{background:#2F806A;}
.connection-status.is-waiting .connection-dot{background:#C08A36;}
.connection-status.is-failed{color:var(--danger);border-color:#E5B7B2;background:var(--danger-soft);}.connection-status.is-failed .connection-dot{background:var(--danger);}
@media(max-width:760px){
  .block-container{padding:1rem .75rem 4rem;}.workspace-header{align-items:flex-start;flex-direction:column;}
  .workspace-badges{justify-content:flex-start;}.document-meta{grid-template-columns:repeat(2,minmax(0,1fr));}
  .document-preview{min-height:15rem;}.convo-head{align-items:flex-start;flex-direction:column;gap:.55rem;}
}
@media(prefers-reduced-motion:reduce){.stButton>button:hover,.stDownloadButton>button:hover{transform:none;}}
/* Clean, repository-inspired workspace refresh. */
:root{
  --paper:#F6F8FA; --surface:#FFFFFF; --ink:#172B4D; --muted:#64748B; --rule:#D8E0EA;
  --accent:#2563EB; --accent-soft:#EAF2FF; --marker:#FFF0A6; --danger:#B42318; --danger-soft:#FEF0EF;
}
.stApp{background:linear-gradient(180deg,#EFF6FF 0,#F6F8FA 19rem)!important;}
[data-testid="stSidebar"]{background:#FFFFFF!important;border-right:1px solid #D8E0EA!important;}
.brand:before{border-radius:9px;background:linear-gradient(145deg,#2563EB,#174EA6);box-shadow:0 4px 10px #2563EB30;}
.workspace-header,.panel-card,.src{border-radius:12px;box-shadow:0 2px 8px #172B4D08;}
.workspace-header{border-top:3px solid #2563EB;}
.workspace-pill{background:#F8FAFC;}
.document-preview,.meta-cell,.chat-surface{background:#F8FAFC;border-color:#E2E8F0;}
.chat-surface [class*="st-key-user_"]{background:#EAF2FF;border:1px solid #D5E5FF;}
.chat-surface [class*="st-key-assistant_"]{background:#FFFFFF;border:1px solid #E2E8F0;}
.stButton>button,.stDownloadButton>button{border-radius:8px;}
.stButton>button:hover,.stDownloadButton>button:hover{box-shadow:0 3px 10px #172B4D12;}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:#2563EB;border-color:#2563EB;box-shadow:0 3px 9px #2563EB25;}
.stButton>button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{background:#174EA6;border-color:#174EA6;}
[data-testid="stFileUploader"] section{background:#F8FAFC;border-color:#B8C7DA;}
[data-testid="stFileUploader"] section:hover{background:#EFF6FF;border-color:#2563EB;}
[data-testid="stChatInput"]:focus-within{box-shadow:0 0 0 3px #2563EB20;}
/* GitHub-like repository home: quiet white surfaces, thin borders, compact rows. */
:root{--paper:#FFFFFF;--surface:#FFFFFF;--ink:#1F2328;--muted:#59636E;--rule:#D1D9E0;--accent:#1F883D;--accent-soft:#DAFBE1;}
.stApp{background:#FFFFFF!important;color:#1F2328!important;}
.block-container{max-width:1440px;padding:1rem clamp(1rem,5.8vw,5rem) 5rem;}
[data-testid="stSidebar"]{background:#F6F8FA!important;border-right:1px solid #D1D9E0!important;}
.brand:before{background:#1F883D;box-shadow:none;border-radius:7px;}
.workspace-header,.panel-card,.src{border-radius:6px;box-shadow:none;}
.workspace-header{border-top:1px solid #D1D9E0;}
.stButton>button,.stDownloadButton>button{border-radius:6px;box-shadow:none;}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:#1F883D;border-color:#1F883D;box-shadow:none;}
.stButton>button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{background:#1A7F37;border-color:#1A7F37;}
.repo-toolbar{display:flex;align-items:center;gap:.65rem;flex-wrap:wrap;margin:.25rem 0 1rem;}
.repo-heading{font:600 1.45rem/1.3 var(--sans);letter-spacing:-.025em;margin:.2rem 0 .9rem;}
.repo-table{border:1px solid #D1D9E0;border-radius:7px;overflow:hidden;margin:.35rem 0 1.25rem;background:#fff;}
.repo-row{display:grid;grid-template-columns:minmax(180px,1.15fr) minmax(160px,1.5fr) minmax(90px,.45fr);gap:1rem;align-items:center;padding:.65rem .85rem;border-bottom:1px solid #D8DEE4;font-size:.9rem;min-height:42px;}
.repo-row:last-child{border-bottom:0}.repo-row.head{background:#F6F8FA;font-weight:600;}
.repo-file{color:#0969DA;font-weight:500;overflow-wrap:anywhere}.repo-message,.repo-time{color:#59636E;}
.repo-about{border-top:1px solid #D8DEE4;padding:.2rem 0 1rem;margin-top:.2rem;}
.repo-about h3{font-size:1rem;margin:.2rem 0 .8rem}.repo-about p{color:#59636E;font-size:.9rem;line-height:1.55;}
.repo-stat{padding:.6rem 0;border-bottom:1px solid #D8DEE4;color:#59636E;font-size:.88rem;}
@media(max-width:760px){.repo-row{grid-template-columns:1fr;gap:.15rem;padding:.7rem}.repo-row.head{display:none}}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------------------
def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_profile() -> dict:
    profile = {"name": "", "active": None, "conversations": {}}
    try:
        if PROFILE_FILE.exists():
            saved = json.loads(PROFILE_FILE.read_text("utf-8"))
            if isinstance(saved, dict):
                profile.update(saved)
        elif LEGACY_MEMORY.exists():  # import history from the original notebook
            old = json.loads(LEGACY_MEMORY.read_text("utf-8"))
            if not isinstance(old, dict):
                return profile
            msgs = [{"role": m["role"], "content": m["content"], "sources": []}
                    for m in old.get("history", [])
                    if isinstance(m, dict) and m.get("role") in ("user", "assistant") and "content" in m]
            profile["name"] = old.get("name", "")
            if msgs:
                cid = uuid.uuid4().hex[:8]
                profile["conversations"][cid] = {"title": "Imported conversation", "created": _now(), "messages": msgs}
                profile["active"] = cid
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return profile


def normalize_profile(profile: dict) -> dict:
    """Fill missing profile fields so old or partial saved state remains safe to use."""
    if not isinstance(profile, dict):
        profile = {}
    conversations = profile.get("conversations")
    if not isinstance(conversations, dict):
        conversations = {}

    normalized_conversations = {}
    for cid, conversation in conversations.items():
        if not isinstance(conversation, dict):
            continue
        conv = dict(conversation)
        conv["title"] = str(conv.get("title") or NEW_TITLE)
        conv["created"] = str(conv.get("created") or _now())
        conv["workspace"] = str(conv.get("workspace") or "My Space")
        messages = conv.get("messages")
        if not isinstance(messages, list):
            messages = []
        conv["messages"] = [
            {**message, "content": str(message.get("content", "")),
             "sources": message.get("sources", []) if isinstance(message.get("sources", []), list) else []}
            for message in messages
            if isinstance(message, dict) and message.get("role") in ("user", "assistant")
        ]
        normalized_conversations[str(cid)] = conv

    active = profile.get("active")
    if not isinstance(active, str) or active not in normalized_conversations:
        active = max(
            normalized_conversations,
            key=lambda cid: normalized_conversations[cid]["created"],
            default=None,
        )
    name = profile.get("name")
    return {
        **profile,
        "name": name.strip() if isinstance(name, str) else "",
        "active": active,
        "conversations": normalized_conversations,
    }


def save_profile() -> None:
    _atomic_write(PROFILE_FILE, json.dumps(st.session_state.profile, indent=2))


class Library:
    """Documents, text passages and their embedding vectors, persisted on disk."""

    def __init__(self, workspace: str = "My Space") -> None:
        self.workspace = workspace
        if workspace == "My Space":
            self.lib_file, self.vec_file = LIB_FILE, VEC_FILE
        else:
            safe = hashlib.sha1(workspace.encode("utf-8")).hexdigest()[:12]
            folder = DATA_DIR / "workspaces" / safe
            self.lib_file, self.vec_file = folder / "library.json", folder / "vectors.npy"
        self.docs: dict[str, dict] = {}
        self.chunks: list[dict] = []
        self.vectors = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.version = 0
        try:
            if self.lib_file.exists() and self.vec_file.exists():
                meta = json.loads(self.lib_file.read_text("utf-8"))
                vecs = np.load(self.vec_file)
                if vecs.ndim == 2 and vecs.shape[0] == len(meta["chunks"]):
                    self.docs, self.chunks, self.vectors = meta["docs"], meta["chunks"], vecs.astype(np.float32)
        except (OSError, ValueError, KeyError):
            pass

    def save(self) -> None:
        _atomic_write(self.lib_file, json.dumps({"docs": self.docs, "chunks": self.chunks}))
        self.vec_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.vec_file.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.save(f, self.vectors)
        tmp.replace(self.vec_file)

    def has_hash(self, h: str) -> bool:
        return any(d["hash"] == h for d in self.docs.values())

    def add(self, doc: dict, chunks: list[dict], vecs: np.ndarray) -> None:
        self.docs[doc["id"]] = doc
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vecs]) if len(self.vectors) else vecs
        self.version += 1
        self.save()

    def remove(self, doc_id: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.docs.pop(doc_id, None)
        self.version += 1
        self.save()

    def search(self, qvec: np.ndarray, qtext: str, k: int, allowed: set[str], lex_weight: float = 0.25) -> list[dict]:
        """Hybrid ranking (semantic + keyword) followed by MMR so results are not near-duplicates."""
        idx = np.array([i for i, c in enumerate(self.chunks) if c["doc_id"] in allowed], dtype=int)
        if idx.size == 0:
            return []
        dense = self.vectors[idx] @ qvec
        lex = lexical_scores(qtext, [self.chunks[i]["text"] for i in idx])
        # Documents can be uploaded before a Gemini key is configured. Those
        # passages have zero vectors, so use keyword ranking until embeddings exist.
        has_embeddings = bool(np.any(np.linalg.norm(self.vectors[idx], axis=1) > 1e-9))
        score = (1 - lex_weight) * dense + lex_weight * lex if has_embeddings else lex
        cand = [int(x) for x in np.argsort(-score)[: max(k * 4, k)]]
        chosen: list[int] = []
        while cand and len(chosen) < k:
            if not chosen:
                best = cand[0]
            else:
                sel = self.vectors[idx[chosen]]
                best = max(cand, key=lambda c: 0.7 * score[c] - 0.3 * float((sel @ self.vectors[idx[c]]).max()))
            chosen.append(best)
            cand.remove(best)
        chosen.sort(key=lambda c: -score[c])
        top = max(float(score[chosen[0]]), 1e-9)
        out = []
        for n, c in enumerate(chosen, 1):
            ch = self.chunks[idx[c]]
            out.append({"n": n, "doc": ch["doc"], "loc": location_label(ch), "text": ch["text"],
                        "strength": float(np.clip(score[c] / top, 0.05, 1.0))})
        return out


def location_label(chunk: dict) -> str:
    if chunk.get("page"):
        return f"Page {chunk['page']}"
    return f"Passage {chunk['idx'] + 1} of {chunk['total']}"


# --------------------------------------------------------------------------------------
# Text processing
# --------------------------------------------------------------------------------------
def terms(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 2]


def lexical_scores(query: str, passages: list[str]) -> np.ndarray:
    q = set(terms(query))
    if not q or not passages:
        return np.zeros(len(passages))
    toks = [set(terms(p)) for p in passages]
    n = len(passages)
    idf = {t: math.log(1 + n / (1 + sum(t in s for s in toks))) for t in q}
    total = sum(idf.values()) or 1.0
    return np.array([sum(idf[t] for t in q if t in s) / total for s in toks])


def extract_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("PDF support needs pypdf. Run: pip install pypdf")
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        pages = []
        for i, p in enumerate(reader.pages, 1):
            t = p.extract_text() or ""
            t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)
            t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)
            pages.append((i, t))
        return pages
    if ext == ".docx":
        try:
            from docx import Document
            d = Document(io.BytesIO(data))
            parts = [p.text for p in d.paragraphs if p.text.strip()]
            for table in d.tables:
                for row in table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
            return [(None, "\n\n".join(parts))]
        except ImportError:
            # DOCX is an OpenXML zip archive; parse its text with the standard library
            # when the optional python-docx package is unavailable.
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    root = ET.fromstring(archive.read("word/document.xml"))
                ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                paragraphs = []
                for node in root.findall(".//w:body/*", ns):
                    if node.tag.endswith("}p"):
                        value = "".join(t.text or "" for t in node.findall(".//w:t", ns)).strip()
                        if value:
                            paragraphs.append(value)
                    elif node.tag.endswith("}tbl"):
                        for row in node.findall(".//w:tr", ns):
                            cells = ["".join(t.text or "" for t in cell.findall(".//w:t", ns)).strip()
                                     for cell in row.findall(".//w:tc", ns)]
                            if any(cells):
                                paragraphs.append(" | ".join(cells))
                return [(None, "\n\n".join(paragraphs))]
            except (KeyError, zipfile.BadZipFile, ET.ParseError) as e:
                raise ValueError("This DOCX file is invalid or unreadable.") from e
    return [(None, data.decode("utf-8", errors="replace"))]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text.replace("\r", "")).strip()
    units: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()):
        if len(para) <= size:
            units.append(para)
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            units.extend([sent] if len(sent) <= size else [sent[i:i + size] for i in range(0, len(sent), size)])
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 1 > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if tail and " " in tail:
                tail = tail.split(" ", 1)[1]
            cur = f"{tail} {u}".strip()
        else:
            cur = f"{cur} {u}" if cur else u
    if cur:
        chunks.append(cur)
    return [c for c in chunks if len(c) >= 40] or chunks


def chunk_pages(pages: list[tuple[int | None, str]], size: int, overlap: int) -> list[dict]:
    out = []
    for page, text in pages:
        out.extend({"page": page, "text": c} for c in split_text(text, size, overlap))
    return out


# --------------------------------------------------------------------------------------
# Gemini helpers
# --------------------------------------------------------------------------------------
def friendly_error(e: Exception) -> str:
    raw = str(e)
    lower = raw.lower()
    if any(marker in lower for marker in ("api_key_invalid", "api key not valid", "invalid api key", "invalid_api_key")):
        return "The API provider rejected this key. Check the key value and confirm it is enabled for the selected API."
    if "401" in lower or "unauthorized" in lower or "authentication" in lower:
        return "Authentication failed. Check that you entered a valid Groq API key."
    if "429" in raw or "resource_exhausted" in lower or "quota" in lower or "rate limit" in lower:
        return "The provider rate limit or quota was reached. Check your account quota or retry later."
    if "not_found" in lower or ("404" in raw and "model" in lower):
        return "The selected model is unavailable. Choose a supported model in Settings."
    if "permission_denied" in lower or "403" in raw:
        return "The provider denied this request. Check key permissions and model access."
    if any(marker in lower for marker in ("winerror 10013", "connection refused", "connectionerror", "network is unreachable")):
        return "The app cannot reach the API because the network or firewall blocked the connection."
    # Never echo a credential if a provider includes one in its exception text.
    safe = re.sub(r"(?:gsk_|AIza)[A-Za-z0-9_-]{12,}", "[redacted key]", raw)
    return safe[:500] or e.__class__.__name__


def connection_badge(state: str, label: str) -> None:
    safe_label = html.escape(label)
    st.markdown(
        f'<div class="connection-status is-{state}" role="status" aria-live="polite">'
        f'<span class="connection-dot" aria-hidden="true"></span><span>{safe_label}</span></div>',
        unsafe_allow_html=True,
    )


def resolve_api_key() -> tuple[str, str]:
    try:
        secret = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        secret = ""
    if secret:
        return secret, ".streamlit/secrets.toml"
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    google_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key, "GEMINI_API_KEY environment variable"
    if google_key:
        return google_key, "GOOGLE_API_KEY environment variable"
    return "", ""


def resolve_groq_key() -> tuple[str, str]:
    try:
        secret = str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        secret = ""
    if secret:
        return secret, ".streamlit/secrets.toml"
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    return (env_key, "GROQ_API_KEY environment variable") if env_key else ("", "")


@st.cache_resource(show_spinner=False)
def get_client(key: str):
    return genai.Client(api_key=key)


@st.cache_resource(show_spinner=False)
def get_groq_client(key: str):
    try:
        from groq import Groq
    except ImportError as e:
        raise RuntimeError("Groq support needs the groq package. Run: pip install groq") from e
    return Groq(api_key=key)


def provider_model(cfg: dict) -> str:
    return (cfg.get("custom_model", "").strip() or cfg.get("model_choice", DEFAULT_MODEL)) \
        if cfg.get("model_choice", DEFAULT_MODEL).startswith("Other") else cfg.get("model_choice", DEFAULT_MODEL)


def generate_text(client, cfg: dict, prompt: str, system: str = "", temperature: float = 0.3,
                  max_tokens: int = 700) -> str:
    if cfg.get("provider", "Groq") == "Gemini":
        r = client.models.generate_content(model=provider_model(cfg), contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system or None, temperature=temperature,
                                               max_output_tokens=max_tokens))
        return (r.text or "").strip()
    response = client.chat.completions.create(model=provider_model(cfg),
        messages=([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}],
        temperature=temperature, max_completion_tokens=max_tokens)
    return (response.choices[0].message.content or "").strip()


def stream_text(client, cfg: dict, prompt: str, system: str, temperature: float):
    if cfg.get("provider", "Groq") == "Gemini":
        for part in client.models.generate_content_stream(model=provider_model(cfg), contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, temperature=temperature)):
            if part.text:
                yield part.text
    else:
        response = client.chat.completions.create(model=provider_model(cfg),
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=temperature, stream=True)
        for part in response:
            delta = part.choices[0].delta.content if part.choices else None
            if delta:
                yield delta


def embed_texts(client, texts: list[str], task: str, progress=None) -> np.ndarray:
    out: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        for attempt in range(4):
            try:
                resp = client.models.embed_content(
                    model=EMBED_MODEL, contents=batch,
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=EMBED_DIM))
                out.extend(e.values for e in resp.embeddings)
                break
            except Exception as e:
                transient = any(t in str(e) for t in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                if attempt == 3 or not transient:
                    raise
                time.sleep(2 ** attempt)
        if progress:
            progress(min(start + EMBED_BATCH, len(texts)), len(texts))
    arr = np.asarray(out, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)


def active_model(cfg: dict) -> str:
    return provider_model(cfg)


def condense_question(client, cfg: dict, history: list[dict], question: str) -> str:
    """Turn a follow-up such as 'and the second one?' into a standalone search query."""
    turns = [m for m in history if not m.get("error")][-6:]
    if not turns:
        return question
    transcript = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in turns)
    prompt = ("Rewrite the final question as a standalone search query that makes sense without the conversation. "
              "Keep names, numbers and technical terms. Return only the query.\n\n"
              f"Conversation:\n{transcript}\n\nFinal question: {question}")
    try:
        return generate_text(client, cfg, prompt, temperature=0, max_tokens=180).strip('"') or question
    except Exception:
        return question


def build_prompt(cfg: dict, name: str, sources: list[dict], history: list[dict], question: str) -> tuple[str, str]:
    grounded = cfg["mode"] == "Documents only"
    system = (
        "You are DocPilot AI, a careful document intelligence assistant that answers from the user's own documents.\n"
        "Rules:\n"
        "- Use the numbered sources provided. After each claim taken from a source, cite it like [1] or [2][3].\n"
        "- Never invent a citation or a source number.\n"
        + ("- If the sources do not contain the answer, say so plainly and suggest what to look for. Do not guess.\n"
           if grounded else
           "- If the sources do not cover something, you may add general knowledge, introduced with the words "
           "'Beyond your documents:' and without citations.\n")
        + f"- {LENGTH_HINTS[cfg['length']]}\n"
        "- Use plain language, short paragraphs, and headings only when the answer is long.\n"
        "- Do not use emojis.\n"
        + (f"- The user's name is {name}. Use it rarely and naturally.\n" if name else ""))
    ctx = "\n\n".join(f"[{s['n']}] {s['doc']}, {s['loc']}\n{s['text']}" for s in sources) or "(no sources available)"
    turns = [m for m in history if not m.get("error")][-8:]
    convo = "\n".join(f"{m['role'].capitalize()}: {m['content'][:1200]}" for m in turns)
    return system, f"Sources:\n{ctx}\n\nConversation so far:\n{convo or '(none)'}\n\nQuestion: {question}"


# --------------------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------------------
CITE_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def render_answer(text: str, n_sources: int) -> str:
    def repl(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", m.group(1))]
        if any(n < 1 or n > n_sources for n in nums):
            return m.group(0)
        return "".join(f'<sup class="cite">{n}</sup>' for n in nums)
    return CITE_RE.sub(repl, text)


def cited_numbers(text: str, n_sources: int) -> set[int]:
    found = set()
    for m in CITE_RE.finditer(text):
        found.update(int(x) for x in re.split(r"\s*[,;]\s*", m.group(1)))
    return {n for n in found if 1 <= n <= n_sources}


def highlight(text: str, query: str) -> str:
    safe = html.escape(re.sub(r"\s+", " ", text))
    words = sorted(set(terms(query)), key=len, reverse=True)[:10]
    if not words:
        return safe
    return re.sub(r"\b(" + "|".join(map(re.escape, words)) + r")\b", r"<mark>\1</mark>", safe, flags=re.I)


def source_card(s: dict, query: str, cited: bool) -> str:
    state = "Cited in answer" if cited else "Retrieved, not cited"
    return (f'<div class="src{" cited" if cited else ""}"><div class="src-head"><span class="src-n">{s["n"]}</span>'
            f'<span class="src-name">{html.escape(s["doc"])}</span><span class="src-loc">{html.escape(s["loc"])}</span>'
            f'<span class="src-state">{state}</span></div>'
            f'<div class="meter" title="Match strength"><span style="width:{int(s["strength"] * 100)}%"></span></div>'
            f'<div class="src-text">{highlight(s["text"], query)}</div></div>')


def conversation_markdown(conv: dict) -> str:
    lines = [f"# {conv['title']}", ""]
    for m in conv["messages"]:
        if m["role"] == "user":
            lines += [f"**Question:** {m['content']}", ""]
        else:
            lines += [m["content"], ""]
            if m.get("sources"):
                lines.append("Sources:")
                lines += [f"- [{s['n']}] {s['doc']}, {s['loc']}" for s in m["sources"]]
                lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# State and actions
# --------------------------------------------------------------------------------------
def new_conversation() -> None:
    ss = st.session_state
    cid = uuid.uuid4().hex[:8]
    ss.profile["conversations"][cid] = {"title": NEW_TITLE, "created": _now(), "messages": [],
                                         "workspace": ss.get("workspace", "My Space")}
    ss.profile["active"] = cid
    ss.conv_select = cid
    save_profile()


def delete_conversation() -> None:
    ss = st.session_state
    convs = ss.profile["conversations"]
    convs.pop(ss.profile["active"], None)
    if convs:
        ss.profile["active"] = max(convs, key=lambda i: convs[i]["created"])
        ss.conv_select = ss.profile["active"]
        save_profile()
    else:
        new_conversation()


def select_conversation() -> None:
    st.session_state.profile["active"] = st.session_state.conv_select
    save_profile()


def set_name() -> None:
    profile = st.session_state.get("profile")
    if not isinstance(profile, dict):
        return
    value = st.session_state.get("name_input", profile.get("name", ""))
    profile["name"] = str(value or "").strip()
    save_profile()


def ask(q: str) -> None:
    st.session_state.pending_prompt = q
    st.session_state.nav_page = "Dashboard"


def move_preview(key: str, step: int, count: int) -> None:
    current = st.session_state.get(key, 0)
    st.session_state[key] = min(max(int(current) + step, 0), max(count - 1, 0))


def regenerate() -> None:
    conv = st.session_state.profile["conversations"][st.session_state.profile["active"]]
    if conv["messages"] and conv["messages"][-1]["role"] == "assistant":
        conv["messages"].pop()
    if conv["messages"] and conv["messages"][-1]["role"] == "user":
        st.session_state.pending_prompt = conv["messages"].pop()["content"]
    save_profile()


class WebSource:
    def __init__(self, name: str, url: str, text: str) -> None:
        self.name = name
        self.source_url = url
        self._data = text.encode("utf-8")

    def getvalue(self) -> bytes:
        return self._data


def _validate_web_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Enter a public http:// or https:// website link.")
    try:
        addresses = {ipaddress.ip_address(item[4][0]) for item in socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))}
    except OSError as exc:
        raise ValueError("Could not find that website. Check the link and try again.") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Only publicly accessible website links can be indexed.")
    return parsed.geturl()


def fetch_web_source(raw_url: str) -> WebSource:
    url = raw_url.strip()
    headers = {"User-Agent": "DocPilotAI/1.0 (public webpage indexing)"}
    for _ in range(6):
        url = _validate_web_url(url)
        with requests.get(url, headers=headers, timeout=(5, 20), allow_redirects=False, stream=True) as response:
            if response.is_redirect or response.is_permanent_redirect:
                target = response.headers.get("Location")
                if not target:
                    raise ValueError("The website returned an invalid redirect.")
                url = urljoin(url, target)
                continue
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if not ("text/html" in content_type or "text/plain" in content_type):
                raise ValueError("That link does not point to a readable HTML or text webpage.")
            data = bytearray()
            for block in response.iter_content(16384):
                data.extend(block)
                if len(data) > 2 * 1024 * 1024:
                    raise ValueError("The webpage is larger than the 2 MB indexing limit.")
            final_url = response.url
        soup = BeautifulSoup(bytes(data), "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else urlparse(final_url).netloc
        for tag in soup(["script", "style", "noscript", "svg", "iframe", "template", "nav", "footer"]):
            tag.decompose()
        body = soup.body or soup
        text = "\n\n".join(line.strip() for line in body.get_text("\n").splitlines() if line.strip())
        text = (f"Website: {title}\nURL: {final_url}\n\n{text}").strip()
        if len(text) < 40:
            raise ValueError("No readable page text was found at that link.")
        return WebSource(f"{title or 'Website'} ({urlparse(final_url).netloc})", final_url, text)
    raise ValueError("The website redirected too many times.")


@st.cache_data(ttl=3600, show_spinner=False)
def search_wikipedia(name: str) -> list[str]:
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": name, "srlimit": 5,
                "format": "json", "formatversion": 2},
        headers={"User-Agent": "DocPilotAI/1.0 (name search)"}, timeout=(5, 15))
    response.raise_for_status()
    return [str(item["title"]) for item in response.json().get("query", {}).get("search", [])]


@st.cache_data(ttl=3600, show_spinner=False)
def wikipedia_summary(title: str) -> dict:
    slug = quote(title.replace(" ", "_"), safe="")
    response = requests.get(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
        headers={"User-Agent": "DocPilotAI/1.0 (name search)"}, timeout=(5, 15))
    response.raise_for_status()
    return response.json()


def ingest(files, client, embedding_client=None) -> None:
    ss, lib = st.session_state, st.session_state.library
    cfg = ss.cfg
    total_files = max(len(files), 1)
    results, bar = [], st.progress(0.0, text="Getting documents ready")
    for fi, f in enumerate(files):
        try:
            bar.progress((fi + 0.08) / total_files, text=f"Reading {f.name}")
            data = f.getvalue()
            h = hashlib.sha256(data).hexdigest()
            if lib.has_hash(h):
                results.append(("warning", f"{f.name} is already in the library."))
                bar.progress((fi + 1) / total_files, text=f"Skipped duplicate: {f.name}")
                continue
            source_url = getattr(f, "source_url", "")
            pages = [(None, data.decode("utf-8", errors="replace"))] if source_url else extract_pages(f.name, data)
            bar.progress((fi + 0.28) / total_files, text=f"Preparing passages from {f.name}")
            chunks = chunk_pages(pages, cfg["chunk_size"], cfg["overlap"])
            if not chunks:
                raise ValueError("No readable text was found. Scanned documents need OCR before they can be indexed.")
            embedding_warning = None
            if embedding_client is not None:
                try:
                    vecs = embed_texts(embedding_client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT",
                                       lambda d, t: bar.progress(
                                           (fi + 0.3 + 0.65 * d / t) / total_files,
                                           text=f"Indexing passages from {f.name}"))
                except Exception as embedding_error:
                    # Keep document indexing available when the optional embedding service is blocked.
                    vecs = np.zeros((len(chunks), EMBED_DIM), dtype=np.float32)
                    embedding_warning = f"Semantic embeddings unavailable; {f.name} was indexed for keyword search."
            else:
                vecs = np.zeros((len(chunks), EMBED_DIM), dtype=np.float32)
            doc_id = h[:12]
            for j, c in enumerate(chunks):
                c.update(doc_id=doc_id, doc=f.name, idx=j, total=len(chunks))
            lib.add({"id": doc_id, "name": f.name, "hash": h, "chunks": len(chunks),
                     "size": len(data), "type": "webpage" if source_url else Path(f.name).suffix.lower().lstrip("."),
                     "url": source_url or None,
                     "pages": len(pages) if Path(f.name).suffix.lower() == ".pdf" else None, "added": _now()},
                    chunks, vecs)
            results.append(("success", f"Added {f.name} with {len(chunks)} passages."))
            if embedding_warning:
                results.append(("warning", embedding_warning))
            bar.progress((fi + 1) / total_files, text=f"Added {f.name}")
        except Exception as e:
            results.append(("error", f"{f.name}: {friendly_error(e)}"))
    bar.empty()
    ss.flash = results
    ss.uploader_key += 1
    st.rerun()


def upload_panel(where: str, client, embedding_client=None) -> None:
    ss = st.session_state
    files = st.file_uploader("Choose PDF, Word, text, Markdown, or CSV files",
                             type=["pdf", "docx", "txt", "md", "csv"], accept_multiple_files=True,
                             key=f"uploader_{where}_{ss.uploader_key}")
    if files:
        if st.button(f"Index {len(files)} document{'s' if len(files) != 1 else ''}",
                     key=f"add_{where}", type="primary", use_container_width=True):
            ingest(files, client, embedding_client)
    url = st.text_input("Or add a public webpage link", key=f"web_url_{where}",
                        placeholder="https://example.com/article")
    if st.button("Index webpage", key=f"add_web_{where}", use_container_width=True):
        if not url.strip():
            st.warning("Paste a webpage link first.")
        else:
            try:
                with st.spinner("Reading webpage and indexing its text..."):
                    ingest([fetch_web_source(url)], client, embedding_client)
            except Exception as e:
                st.error(friendly_error(e))

    st.markdown("**Or search a name**")
    name_query = st.text_input("Name to look up", key=f"wiki_name_{where}",
                               placeholder="e.g. A. P. J. Abdul Kalam")
    if st.button("Search name", key=f"wiki_search_{where}", use_container_width=True):
        if not name_query.strip():
            st.warning("Enter a name to search.")
        else:
            try:
                with st.spinner("Searching Wikipedia..."):
                    matches = search_wikipedia(name_query.strip())
                st.session_state[f"wiki_matches_{where}"] = matches
                st.session_state[f"wiki_query_{where}"] = name_query.strip()
                if not matches:
                    st.info("No matching Wikipedia page was found.")
            except Exception as e:
                st.error(f"Could not search Wikipedia: {friendly_error(e)}")

    matches = st.session_state.get(f"wiki_matches_{where}", [])
    if matches:
        title = st.selectbox("Choose the matching page", matches, key=f"wiki_choice_{where}")
        try:
            with st.spinner("Loading page details..."):
                details = wikipedia_summary(title)
            extract = str(details.get("extract", "")).strip()
            thumbnail = details.get("thumbnail", {}).get("source")
            page_url = (details.get("content_urls", {}).get("desktop", {}).get("page")
                        or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='')}")
            st.markdown(f"### {details.get('title', title)}")
            if thumbnail:
                st.image(thumbnail, caption=details.get("title", title), use_container_width=True)
            st.write(extract or "No short summary is available for this page.")
            st.link_button("Open Wikipedia page", page_url, use_container_width=True)
            if st.button("Add this page to chat library", key=f"wiki_add_{where}", use_container_width=True):
                with st.spinner("Indexing Wikipedia page..."):
                    ingest([fetch_web_source(page_url)], client, embedding_client)
        except Exception as e:
            st.error(f"Could not load that page: {friendly_error(e)}")


def suggest_questions(client, allowed: set[str]) -> list[str]:
    lib, cfg = st.session_state.library, st.session_state.cfg
    pool = [c for c in lib.chunks if c["doc_id"] in allowed]
    if not pool:
        return []
    step = max(1, len(pool) // 6)
    sample = "\n\n".join(f"({c['doc']}) {c['text'][:700]}" for c in pool[::step][:6])
    prompt = ("Based on these excerpts, write 4 specific questions a student could ask to study the material. "
              "Return only a JSON array of 4 strings.\n\n" + sample)
    raw = re.sub(r"^```(?:json)?|```$", "", generate_text(client, cfg, prompt, temperature=0.6).strip(), flags=re.M).strip()
    try:
        qs = [str(q) for q in json.loads(raw)]
    except ValueError:
        qs = [ln.strip(" -*0123456789.") for ln in raw.splitlines() if "?" in ln]
    return qs[:4]


def answer_question(client, embedding_client, question: str, allowed: set[str]) -> None:
    ss, lib, cfg = st.session_state, st.session_state.library, st.session_state.cfg
    conv = ss.profile["conversations"][ss.profile["active"]]
    history = list(conv["messages"])
    conv["messages"].append({"role": "user", "content": question, "sources": []})
    if conv["title"] == NEW_TITLE:
        conv["title"] = question[:48] + ("..." if len(question) > 48 else "")
    save_profile()

    with st.container(key=f"user_live"):
        st.markdown(question)

    sources, query, error = [], question, None
    with st.container(key="assistant_live"):
        try:
            if lib.chunks and allowed:
                with st.status("Searching your documents", expanded=False) as status:
                    if cfg["rewrite"]:
                        query = condense_question(client, cfg, history, question)
                    semantic_ok = embedding_client is not None
                    if semantic_ok:
                        try:
                            qv = embed_texts(embedding_client, [query], "RETRIEVAL_QUERY")[0]
                            sources = lib.search(qv, query, cfg["top_k"], allowed)
                        except Exception:
                            semantic_ok = False
                    if not semantic_ok:
                        sources = lib.search(np.zeros(EMBED_DIM, dtype=np.float32), query,
                                             cfg["top_k"], allowed, lex_weight=1.0)
                    label = (f"Found {len(sources)} relevant passage{'s' if len(sources) != 1 else ''}"
                             if semantic_ok else "Semantic search unavailable; keyword search used")
                    status.update(label=label, state="complete")
            system, prompt = build_prompt(cfg, ss.profile["name"], sources, history, question)
            holder, acc = st.empty(), ""
            for part in stream_text(client, cfg, prompt, system, cfg["temperature"]):
                acc += part
                holder.markdown(render_answer(acc, len(sources))
                                + ' <span class="typing-caret" aria-hidden="true"></span>',
                                unsafe_allow_html=True)
            acc = acc.strip() or "No answer was generated. Try rephrasing the question."
        except Exception as e:
            error, acc = True, friendly_error(e)

    conv["messages"].append({"role": "assistant", "content": acc, "sources": sources, "query": query,
                             **({"error": True} if error else {})})
    save_profile()
    st.rerun()


# --------------------------------------------------------------------------------------
# Initialise and workspace selection
# --------------------------------------------------------------------------------------
ss = st.session_state
if "profile" not in ss:
    ss.profile = load_profile()
ss.profile = normalize_profile(ss.profile)
ss.profile.setdefault("workspaces", ["My Space"])
pending_workspace = ss.pop("pending_workspace", None)
if pending_workspace in ss.profile["workspaces"]:
    ss.workspace = pending_workspace
if "workspace" not in ss or ss.workspace not in ss.profile["workspaces"]:
    ss.workspace = "My Space"
if "loaded_workspace" not in ss or ss.loaded_workspace != ss.workspace:
    ss.library = Library(ss.workspace)
    ss.loaded_workspace = ss.workspace
    ss.suggestions = {}
    ss.search_results = []
if not isinstance(ss.get("uploader_key"), int):
    ss.uploader_key = 0
if not isinstance(ss.get("suggestions"), dict):
    ss.suggestions = {}
if not isinstance(ss.get("name_input"), str):
    ss.name_input = ss.profile.get("name", "")
ss.setdefault("nav_page", "Dashboard")
ss.setdefault("dark_mode", False)
ss.setdefault("show_groq_key", False)
ss.setdefault("groq_api_key", "")
ss.setdefault("gemini_key_input", "")
active_id = ss.profile.get("active")
workspace_convs = {cid: c for cid, c in ss.profile["conversations"].items()
                   if c.get("workspace", "My Space") == ss.workspace}
if active_id not in workspace_convs:
    if workspace_convs:
        ss.profile["active"] = max(workspace_convs, key=lambda cid: workspace_convs[cid]["created"])
        save_profile()
    else:
        new_conversation()

lib: Library = ss.library
profile = ss.profile
workspace_key = hashlib.sha1(ss.workspace.encode("utf-8")).hexdigest()[:8]

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<p class="brand">DocPilot AI</p><p class="tagline">Document Intelligence</p>', unsafe_allow_html=True)
    ws_options = profile["workspaces"]
    if ss.workspace not in ws_options:
        ws_options.append(ss.workspace)
    st.selectbox("Workspace", ws_options, key="workspace")
    with st.form("new_workspace_form", clear_on_submit=True):
        new_ws = st.text_input("Create workspace", placeholder="Workspace name", label_visibility="collapsed")
        if st.form_submit_button("Add workspace", use_container_width=True) and new_ws.strip():
            value = new_ws.strip()[:48]
            if value not in profile["workspaces"]:
                profile["workspaces"].append(value)
                save_profile()
            ss.pending_workspace = value
            st.rerun()
    st.radio("Navigate", ["Dashboard", "My Documents", "Search", "AI Tools", "Settings"], key="nav_page", label_visibility="collapsed")
    st.toggle("Dark mode", key="dark_mode")
    if ss.dark_mode:
        st.markdown("<style>:root{color-scheme:dark;--paper:#211A1E;--surface:#30252B;--ink:#F8EDF2;--muted:#C9AEB9;--rule:#59434D;--accent:#E58AB0;--accent-soft:#4A303C;--marker:#6A5A30;--danger-soft:#452A2B}.stApp{background:radial-gradient(ellipse at 58% -12%,#49303B 0,transparent 36rem),var(--paper)!important;color:var(--ink)!important}[data-testid='stSidebar']{background:#30232B!important;border-color:var(--rule)!important}.panel-card,.workspace-header,.src,[data-testid='stExpander'],[data-testid='stChatInput']{background:var(--surface)!important;border-color:var(--rule)!important}.workspace-pill,.document-preview,.meta-cell,.chat-surface,[data-testid='stFileUploader'] section{background:#382B32!important;border-color:var(--rule)!important}.chat-surface [class*='st-key-user_']{background:#48313D!important}.chat-surface [class*='st-key-assistant_']{background:var(--surface)!important;border-color:var(--rule)!important}.stButton>button,.stDownloadButton>button{background:var(--surface)!important;color:var(--ink)!important;border-color:var(--rule)!important}.stButton>button[kind='primary'],button[data-testid='stBaseButton-primary']{background:var(--accent)!important;color:#211A1E!important}.workspace-pill.good{background:#253A32!important;color:#A7D6BA!important}.workspace-pill.warn{background:#443625!important;color:#E6C88F!important}mark{color:#211A1E!important}[data-testid='stBottom']>div{background:var(--paper)!important}</style>", unsafe_allow_html=True)
    st.markdown('<p class="side-h">Quick Upload</p>', unsafe_allow_html=True)
    st.caption("PDF / DOCX / TXT / CSV / Markdown")
    key_input = st.text_input("Groq API key", key="groq_api_key", type="default" if ss.show_groq_key else "password", placeholder="gsk_...", help="Kept in this browser session only. For server configuration use .streamlit/secrets.toml.")
    st.toggle("Show Groq API key", key="show_groq_key")
    groq_key = key_input.strip() or resolve_groq_key()[0]
    gemini_key = ss.gemini_key_input.strip() or resolve_api_key()[0]
    client = get_groq_client(groq_key) if groq_key else None
    embedding_client = get_client(gemini_key) if gemini_key else None
    tested_model = ss.get("custom_model", "").strip() if ss.get("model_choice", DEFAULT_MODEL).startswith("Other") else ss.get("model_choice", DEFAULT_MODEL)
    connection_target = hashlib.sha256(f"{groq_key}|{tested_model}".encode("utf-8")).hexdigest() if groq_key else ""
    with st.expander("Upload and index", expanded=True):
        upload_panel("side", client, embedding_client)
    st.markdown('<p class="side-h">My Documents</p>', unsafe_allow_html=True)
    if lib.docs:
        for d in sorted(lib.docs.values(), key=lambda d: d.get("added", ""), reverse=True):
            r1, r2 = st.columns([5, 1], vertical_alignment="center")
            r1.checkbox(d["name"], value=True, key=f"use_{workspace_key}_{d['id']}", help=f"{d['chunks']} passages")
            if r2.button("Remove", key=f"rm_{d['id']}", help="Remove document from this workspace"):
                lib.remove(d["id"])
                st.rerun()
    else:
        st.caption("Indexed documents will appear here.")
    with st.expander("Settings", expanded=ss.nav_page == "Settings"):
        st.text_input("Your name", key="name_input", on_change=set_name, placeholder="Personalize answers")
        if ss.get("model_choice") not in MODEL_CHOICES:
            ss.model_choice = DEFAULT_MODEL
        st.selectbox("Answer model", MODEL_CHOICES, key="model_choice")
        st.text_input("Custom model name", key="custom_model", placeholder="Exact Groq model name", disabled=not ss.model_choice.startswith("Other"))
        st.selectbox("Answer source", ["Documents only", "Documents and general knowledge"], key="mode")
        st.select_slider("Answer length", list(LENGTH_HINTS), value=ss.get("length", "Balanced"), key="length")
        st.slider("Passages to retrieve", 2, 12, int(ss.get("top_k", 5)), key="top_k")
        st.slider("Creativity", 0.0, 1.0, float(ss.get("temperature", 0.3)), 0.1, key="temperature")
        st.toggle("Rewrite follow-up questions before searching", value=bool(ss.get("rewrite", True)), key="rewrite")
        st.slider("Passage size (characters)", 400, 2000, int(ss.get("chunk_size", 1000)), 100, key="chunk_size")
        st.slider("Passage overlap (characters)", 0, 400, int(ss.get("overlap", 150)), 25, key="overlap")
        st.caption("Semantic embeddings use your optional Gemini key. Without it, search uses keywords.")
        ss.gemini_key_input = st.text_input("Optional Gemini embedding key", value=ss.gemini_key_input, type="password", placeholder="For semantic search")
        if st.button("Test connection", type="primary", use_container_width=True):
            if not groq_key:
                ss.api_test = {"ok": False, "target": "", "message": "Add a Groq API key above to test the connection."}
            else:
                try:
                    cfg_test = {"provider": "Groq", "model_choice": ss.get("model_choice", DEFAULT_MODEL), "custom_model": ss.get("custom_model", "")}
                    generate_text(client, cfg_test, "Reply with exactly OK.", temperature=0, max_tokens=8)
                    ss.api_test = {"ok": True, "model": active_model(cfg_test), "target": connection_target}
                except Exception as e:
                    ss.api_test = {"ok": False, "target": connection_target, "message": friendly_error(e)}
        test = ss.get("api_test", {})
        if test and test.get("target") == connection_target:
            connection_badge("connected" if test.get("ok") else "failed", f"Connected | {test.get('model')}" if test.get("ok") else test.get("message", "Connection failed"))
        elif groq_key:
            connection_badge("waiting", "Key or model changed | test connection")
        else:
            connection_badge("idle", "Groq API key not configured")
    with st.expander("Chat history", expanded=False):
        convs = {cid: c for cid, c in profile["conversations"].items()
                 if c.get("workspace", "My Space") == ss.workspace}
        ids = sorted(convs, key=lambda i: convs[i]["created"], reverse=True)
        if ids:
            if ss.get("conv_select") not in ids:
                ss.conv_select = profile["active"]
            st.selectbox("Conversation", ids, format_func=lambda i: convs[i]["title"], key="conv_select", on_change=select_conversation)
        a, b = st.columns(2)
        a.button("New chat", on_click=new_conversation, use_container_width=True)
        b.button("Delete", on_click=delete_conversation, use_container_width=True)

ss.cfg = {k: ss.get(k, d) for k, d in {
    "model_choice": DEFAULT_MODEL, "custom_model": "", "mode": "Documents only", "length": "Balanced",
    "top_k": 5, "temperature": 0.3, "rewrite": True, "chunk_size": 1000, "overlap": 150}.items()}
ss.cfg["provider"] = "Groq"
allowed = {i for i in lib.docs if ss.get(f"use_{workspace_key}_{i}", True)}

# --------------------------------------------------------------------------------------
# Main workspace dashboard
# --------------------------------------------------------------------------------------
for kind, msg in ss.pop("flash", []):
    {"success": st.success, "warning": st.warning, "error": st.error}[kind](msg)

page = ss.nav_page
conv = profile["conversations"][profile["active"]]
messages = conv["messages"]
name = profile["name"].strip() or "there"
selected_docs = [lib.docs[i] for i in allowed if i in lib.docs]
total_chunks = sum(d.get("chunks", 0) for d in selected_docs)
active_doc_id = ss.get("preview_doc")
if active_doc_id not in allowed:
    active_doc_id = next(iter(allowed), None)
    ss.preview_doc = active_doc_id
active_doc = lib.docs.get(active_doc_id) if active_doc_id else None
api_state = "connected" if ss.get("api_test", {}).get("ok") and ss.get("api_test", {}).get("target") == connection_target else "warn" if client else "idle"
api_text = "Groq connected" if api_state == "connected" else "Groq key needed" if not client else "Connection not tested"

if page == "Dashboard":
    # Repository-style workspace overview, matching the reference layout.
    repo_main, repo_about = st.columns([5, 1.15], gap="large")
    with repo_main:
        st.markdown(f'<p class="repo-heading">{html.escape(ss.workspace)}</p>', unsafe_allow_html=True)
        toolbar_a, toolbar_b, toolbar_c = st.columns([3.2, 1.15, 1], gap="small")
        toolbar_a.text_input("Go to file", placeholder="Find a document...", key="repo_filter", label_visibility="collapsed")
        toolbar_b.selectbox("Branch", ["main"], label_visibility="collapsed", key="repo_branch")
        toolbar_c.button("＋ Add file", key="repo_add_file", use_container_width=True, on_click=lambda: setattr(ss, "nav_page", "My Documents"))
        all_repo_docs = sorted(lib.docs.values(), key=lambda d: d.get("name", "").lower())
        filter_text = ss.get("repo_filter", "").strip().lower()
        visible_repo_docs = [d for d in all_repo_docs if filter_text in d.get("name", "").lower()]
        if visible_repo_docs:
            rows = ['<div class="repo-row head"><span>Name</span><span>Latest activity</span><span>Updated</span></div>']
            for d in visible_repo_docs:
                filename = html.escape(d.get("name", "Untitled"))
                kind = html.escape(d.get("type", "file").upper())
                rows.append(f'<div class="repo-row"><span class="repo-file">▤ &nbsp;{filename}</span><span class="repo-message">{kind} · {int(d.get("chunks", 0))} passages indexed</span><span class="repo-time">{html.escape(str(d.get("added", "Recently"))[:10])}</span></div>')
            st.markdown('<div class="repo-table">'+''.join(rows)+'</div>', unsafe_allow_html=True)
        else:
            empty_text = "No files match your search." if all_repo_docs and filter_text else "This workspace is empty. Upload a document to get started."
            st.markdown(f'<div class="repo-table"><div class="repo-row">{html.escape(empty_text)}</div></div>', unsafe_allow_html=True)
    with repo_about:
        st.markdown(f'<div class="repo-about"><h3>About</h3><p>Document workspace for {html.escape(ss.workspace)}.</p><div class="repo-stat">▣ &nbsp; Readme</div><div class="repo-stat">◉ &nbsp; Activity</div><div class="repo-stat">{len(lib.docs)} documents</div><div class="repo-stat">{total_chunks if "total_chunks" in locals() else sum(d.get("chunks",0) for d in lib.docs.values())} passages indexed</div></div>', unsafe_allow_html=True)
    pills = (f'<span class="workspace-pill">{html.escape(ss.workspace)}</span>'
             f'<span class="workspace-pill">{html.escape(active_model(ss.cfg))}</span>'
             f'<span class="workspace-pill {"good" if api_state == "connected" else "warn"}">{html.escape(api_text)}</span>'
             f'<span class="workspace-pill">Docs: {len(selected_docs)}</span>'
             f'<span class="workspace-pill">Chunks: {total_chunks}</span>')
    doc_title = html.escape(active_doc["name"]) if active_doc else "No document selected"
    st.markdown(f'<div class="workspace-header"><div><p class="workspace-title">Document: {doc_title}</p><p class="workspace-subtitle">Welcome back, {html.escape(name)} | {html.escape(ss.workspace)} | Model: {html.escape(active_model(ss.cfg))}</p></div><div class="workspace-badges">{pills}</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.3, .92], gap="medium")
    with left:
        if active_doc:
            docs_options = list(allowed)
            st.selectbox("Current document", docs_options, format_func=lambda i: lib.docs[i]["name"], key="preview_doc")
            active_doc_id = ss.preview_doc
            active_doc = lib.docs[active_doc_id]
            file_path = Path(active_doc["name"])
            try:
                # Source text remains indexed in chunks so previews survive app restarts.
                doc_chunks = [c for c in lib.chunks if c["doc_id"] == active_doc_id]
                pages_map = {}
                for c in doc_chunks:
                    label = c.get("page") or (c.get("idx", 0) + 1)
                    pages_map.setdefault(label, []).append(c["text"])
                page_numbers = sorted(pages_map) or [1]
                pkey = f"page_{active_doc_id}"
                if not isinstance(ss.get(pkey), int): ss[pkey] = 0
                page_index = min(ss[pkey], len(page_numbers) - 1)
                n1, n2, n3 = st.columns([1, 2, 1])
                n1.button("Prev", key="preview_prev", on_click=move_preview, args=(pkey, -1, len(page_numbers)), use_container_width=True, disabled=page_index == 0)
                n2.markdown(f'<p style="text-align:center;padding:.35rem">Page {page_index + 1} of {len(page_numbers)}</p>', unsafe_allow_html=True)
                n3.button("Next", key="preview_next", on_click=move_preview, args=(pkey, 1, len(page_numbers)), use_container_width=True, disabled=page_index >= len(page_numbers)-1)
                text_preview = "\n\n".join(pages_map.get(page_numbers[page_index], []))
                st.markdown(f'<div class="document-preview"><strong>{html.escape(active_doc["name"])} | Document</strong><hr>{html.escape(text_preview[:12000])}</div>', unsafe_allow_html=True)
                ext = active_doc.get("type", file_path.suffix.lstrip(".")).upper() or "FILE"
                size = active_doc.get("size", 0)
                page_count = active_doc.get("pages") or len(page_numbers)
                st.markdown('<div class="panel-card"><p class="panel-title">Document Metadata</p><div class="document-meta">'
                    + "".join(f'<div class="meta-cell"><span class="meta-label">{lab}</span><span class="meta-value">{val}</span></div>' for lab,val in [("Size", f"{size/1024:.1f} KB"),("Type",ext),("Pages",str(page_count)),("Status","Indexed")])
                    + '</div></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="panel-card"><p class="panel-title">Document Processing Stats</p><p class="panel-subtitle">{len(doc_chunks)} passages indexed | {"Semantic + keyword hybrid" if embedding_client else "Keyword search (add Gemini key for semantic vectors)"}</p></div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Could not display this document preview: {friendly_error(e)}")
        else:
            st.markdown('<div class="panel-card"><p class="panel-title">Your documents</p><p class="panel-subtitle">Upload files in the sidebar to preview and index them here.</p></div>', unsafe_allow_html=True)
            upload_panel("dashboard", client, embedding_client)
    with right:
        st.markdown('<div class="panel-card"><p class="panel-title">Document Intelligence</p><p class="panel-subtitle">DocPilot Assistant | Hybrid RAG</p></div>', unsafe_allow_html=True)
        if messages:
            st.download_button("Export conversation", conversation_markdown(conv),
                               file_name="conversation.md", mime="text/markdown")
        prompt_cols = st.container()
        with prompt_cols:
            st.markdown('<p class="quick-prompt-label">Ask a question below or pick a quick prompt:</p>', unsafe_allow_html=True)
            for quick_i, (label, question) in enumerate([("Summarise the main ideas", "Summarise the main ideas in my selected documents."),("List key recommendations", "List the key recommendations in my selected documents."),("Define the key terms", "Define the key terms used in my selected documents.")]):
                st.button(label, key=f"quick_{quick_i}", on_click=ask, args=(question,), use_container_width=True, disabled=not allowed)
        st.markdown('<div class="chat-surface">', unsafe_allow_html=True)
        if not messages:
            st.info("Your document assistant is ready. Ask a question or choose a quick prompt.")
        for i, m in enumerate(messages[-8:]):
            with st.container(key=f"chat_{i}_{m['role']}"):
                if m["role"] == "user":
                    st.markdown(f"**You**  \n{m['content']}")
                elif m.get("error"):
                    st.error(m["content"])
                else:
                    st.markdown(render_answer(m["content"], len(m.get("sources", []))), unsafe_allow_html=True)
                    srcs = m.get("sources", [])
                    if srcs:
                        cited = cited_numbers(m["content"], len(srcs))
                        with st.expander(f"Sources | {len(cited)} cited / {len(srcs)} retrieved"):
                            for src in srcs:
                                st.markdown(source_card(src, m.get("query", ""), src["n"] in cited), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        if messages and messages[-1]["role"] == "assistant":
            st.button("Regenerate answer", key="regen_dashboard", on_click=regenerate)
        can_chat = bool(client) and (bool(allowed) or ss.cfg["mode"] != "Documents only")
        typed = st.chat_input("Ask Document Intelligence?" if can_chat else ("Add your Groq key and select a document to start"), disabled=not can_chat)
        if typed:
            answer_question(client, embedding_client, typed.strip(), allowed)
        pending = ss.pop("pending_prompt", None)
        if pending and can_chat:
            answer_question(client, embedding_client, pending.strip(), allowed)
elif page == "My Documents":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">My Documents</p><p class="workspace-subtitle">Manage files indexed in this workspace</p></div></div>', unsafe_allow_html=True)
    upload_panel("documents", client, embedding_client)
    if lib.docs:
        for did, doc in sorted(lib.docs.items(), key=lambda pair: pair[1].get("added", ""), reverse=True):
            with st.container(border=True):
                a,b,c = st.columns([4,2,1])
                a.markdown(f"**{html.escape(doc['name'])}**  \n{doc.get('chunks',0)} passages")
                b.caption(f"{doc.get('type','').upper()} | {doc.get('size',0)/1024:.1f} KB")
                if c.button("Remove", key=f"remove_page_{did}"):
                    lib.remove(did); st.rerun()
    else:
        st.info("No documents yet. Upload a PDF, DOCX, TXT, CSV, or Markdown file to get started.")
elif page == "Search":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">Search your documents</p><p class="workspace-subtitle">Hybrid semantic and keyword retrieval across selected files</p></div></div>', unsafe_allow_html=True)
    query = st.text_input("Search query", placeholder="Find a concept, phrase, or answer?", key="search_query")
    if st.button("Search", type="primary", disabled=not query.strip() or not allowed):
        try:
            qvec = np.zeros(EMBED_DIM, dtype=np.float32)
            semantic_ok = False
            if embedding_client:
                try:
                    qvec = embed_texts(embedding_client, [query], "RETRIEVAL_QUERY")[0]
                    semantic_ok = True
                except Exception:
                    st.info("Semantic search is unavailable; showing keyword matches instead.")
            ss.search_results = lib.search(qvec, query, int(ss.cfg["top_k"]), allowed,
                                           lex_weight=0.35 if semantic_ok else 1.0)
        except Exception as e:
            st.error(friendly_error(e)); ss.search_results = []
    for src in ss.get("search_results", []):
        st.markdown(source_card(src, query, False), unsafe_allow_html=True)
elif page == "AI Tools":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">AI Tools</p><p class="workspace-subtitle">Study prompts generated from your indexed documents</p></div></div>', unsafe_allow_html=True)
    if st.button("Generate study questions", type="primary", disabled=not allowed or not client):
        try:
            with st.spinner("Reading document passages..."):
                ss.suggestions[(lib.version, tuple(sorted(allowed)))] = suggest_questions(client, allowed)
        except Exception as e:
            st.error(friendly_error(e))
    generated = ss.suggestions.get((lib.version, tuple(sorted(allowed))), [])
    for i, question in enumerate(generated):
        st.button(question, key=f"tool_question_{i}", on_click=ask, args=(question,), use_container_width=True)
    for label, question in [("Summarise the main ideas", "Summarise the main ideas in my selected documents."),("List key recommendations", "List the key recommendations in my selected documents."),("Define key terms", "Define the key terms used in my selected documents.")]:
        st.button(label, key="tool_"+label, on_click=ask, args=(question,), use_container_width=True, disabled=not allowed)
else:
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">Settings</p><p class="workspace-subtitle">Provider, retrieval, answer style, and connection status</p></div></div>', unsafe_allow_html=True)
    st.info("Use the sidebar Settings section to configure your Groq key, model, retrieval depth, and answer style. Keys are never written to your conversation history.")
    test = ss.get("api_test", {})
    if test.get("ok"):
        connection_badge("connected", f"Connected | {test.get('model')}")
    elif client:
        connection_badge("waiting", "Groq key provided | run Test connection in the sidebar")
    else:
        connection_badge("idle", "Groq API key not configured")
