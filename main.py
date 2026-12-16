"""
Nexora AI: a multimodal assistant for chat, documents, images and websites.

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
import mimetypes
import json
import math
import os
import posixpath
import re
import socket
import subprocess
import tempfile
import shutil
import base64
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
import streamlit.components.v1 as components

from nexora_auth import (
    get_or_create_local_user, init_db, load_profile as load_user_profile,
    save_profile as save_user_profile,
    save_settings as save_user_settings, load_settings as load_user_settings,
    sync_files as sync_user_files, update_display_name,
)

st.set_page_config(page_title="Nexora AI", page_icon="\u2726", layout="wide", initial_sidebar_state="expanded")

clipboard_component = components.declare_component(
    "nexora_clipboard_paste", path=str(Path(__file__).parent / "nexora_clipboard")
)

try:
    from google import genai
    from google.genai import types
except ImportError:
    st.error("The google-genai package is not installed. Run: pip install google-genai")
    st.stop()

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
ROOT_DATA_DIR = Path(os.environ.get("MARGINALIA_DATA", "marginalia_data"))
DATA_DIR = ROOT_DATA_DIR
PROFILE_FILE = DATA_DIR / "profile.json"
LIB_FILE = DATA_DIR / "library.json"
VEC_FILE = DATA_DIR / "vectors.npy"
LEGACY_MEMORY = Path("memory.json")  # file written by the original notebook

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
EMBED_BATCH = 50
DEFAULT_MODEL = "openai/gpt-oss-20b"
MODEL_CHOICES = [DEFAULT_MODEL, "openai/gpt-oss-120b", "Other (type a name)"]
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
NEXORA_THEME = """
:root{--nx-ink:#241D49;--nx-muted:#7E789C;--nx-purple:#7049F7;--nx-violet:#9A80FF;--nx-mint:#49D9C4;--nx-line:#EAE6F8;--nx-canvas:#F7F6FC;--nx-surface:#FFFFFF;--nx-lav:#F1EEFF;}
.stApp{background:radial-gradient(ellipse at 56% -18%,#EDE8FF 0,transparent 40rem),var(--nx-canvas)!important;color:var(--nx-ink)!important;}
.block-container{max-width:1600px;padding:1.25rem clamp(.8rem,2vw,2rem) 5rem;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#211A52 0%,#2D216D 100%)!important;border-right:1px solid #372B78!important;}
[data-testid="stSidebar"] *{color:#F7F5FF!important;}
[data-testid="stSidebar"] [data-testid="stExpander"]{background:#ffffff12!important;border-color:#ffffff27!important;}
[data-testid="stSidebar"] input{color:#241D49!important;}
.brand{font:800 1.32rem/1.1 var(--sans);color:#fff!important;letter-spacing:-.035em;margin:.2rem 0 0;}
.brand:before{content:"N";display:grid;place-items:center;width:2.2rem;height:2.2rem;border-radius:11px;background:linear-gradient(135deg,#A98AFF,#6E49F5);color:#fff;font-size:1.15rem;box-shadow:0 7px 20px #7C5BFF55;}
.tagline{color:#C8C1F0!important;font-size:.72rem;margin:.3rem 0 1rem;padding-left:2.85rem;}
.user-chip{display:flex;align-items:center;gap:.62rem;margin:.5rem 0 1rem;padding:.55rem .65rem;border:1px solid #ffffff22;border-radius:12px;background:#ffffff0b;font-weight:600;font-size:.86rem;}
.user-avatar{display:grid;place-items:center;width:2rem;height:2rem;border-radius:50%;background:#F7A6C8;color:#4A235B!important;font-weight:800;}
.user-chip small{display:block;color:#B8E8CF!important;font-size:.67rem;font-weight:500;margin-top:.08rem;}
[data-testid="stRadio"] label{border-radius:10px;padding:.46rem .62rem;margin:.08rem 0;}
[data-testid="stRadio"] label:hover{background:#ffffff16!important;}
[data-testid="stRadio"] label:has(input:checked){background:#7049F7!important;color:white!important;}
[data-testid="stSidebar"] .stButton>button{background:#ffffff12!important;border-color:#ffffff26!important;color:white!important;border-radius:10px;}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:linear-gradient(105deg,#784DFF,#6840EE)!important;border-color:#8C6CFF!important;box-shadow:0 7px 18px #4930AF55;}
.workspace-header,.panel-card,.src{border:1px solid var(--nx-line);border-radius:17px;background:#fff;box-shadow:0 8px 30px #4134750A;}
.workspace-header{border-top:0;padding:1rem 1.2rem;}
.workspace-title{font:750 1.16rem/1.2 var(--sans);color:var(--nx-ink);}
.workspace-subtitle,.panel-subtitle{color:var(--nx-muted);}
.stButton>button,.stDownloadButton>button{border:1px solid var(--nx-line);border-radius:11px;color:var(--nx-ink);background:#fff;min-height:2.55rem;transition:transform .15s ease,box-shadow .15s ease,border-color .15s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#B8A7FF;color:var(--nx-purple);box-shadow:0 7px 20px #7049F71A;transform:translateY(-1px);}
.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:linear-gradient(105deg,#784DFF,#643DEB);border-color:#7049F7;color:white;box-shadow:0 6px 18px #7049F733;}
.stButton>button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{background:#5E3BDF;color:white;}
[data-testid="stChatInput"]{background:#fff;border:1px solid #DED8F5;border-radius:19px;box-shadow:0 9px 28px #392A720F;}
[data-testid="stChatInput"]:focus-within{border-color:#9D87FF;box-shadow:0 0 0 3px #7049F71B,0 9px 28px #392A7210;}
[data-testid="stChatMessage"]{border:1px solid var(--nx-line);border-radius:17px;background:#fff;padding:.9rem 1rem;margin:.65rem 0;}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){background:#F1EEFF;}
.nx-welcome{padding:1.1rem 1.3rem;margin:.1rem 0 .75rem;border:1px solid #E9E5F8;border-radius:20px;background:linear-gradient(110deg,#fff 0%,#FBFAFF 64%,#F0ECFF 100%);box-shadow:0 9px 30px #392A7209;}
.nx-eyebrow{color:#7655E8;font-size:.64rem;letter-spacing:.15em;font-weight:800;}
.nx-welcome h1{font-size:clamp(1.5rem,2.1vw,2rem);letter-spacing:-.045em;color:#241D49;margin:.27rem 0 .12rem;}
.nx-welcome p{color:#797493;margin:.2rem 0 .7rem;font-size:.84rem;}
.nx-pills{display:flex;gap:.4rem;flex-wrap:wrap;}
.nx-pills span{padding:.31rem .58rem;background:#F3F0FF;border:1px solid #E7E1FF;border-radius:999px;color:#655B8F;font-size:.67rem;}
.nx-empty{text-align:center;padding:1.6rem .5rem .8rem;}
.nx-empty h2{font-size:1.35rem;letter-spacing:-.035em;margin:.3rem 0;color:#30285E;}
.nx-empty p{font-size:.82rem;color:#8580A1;}
.nx-orb{display:grid;place-items:center;width:3.25rem;height:3.25rem;border-radius:17px;margin:0 auto .55rem;color:white;font-size:1.6rem;background:linear-gradient(140deg,#A58DFF,#7049F7);box-shadow:0 10px 22px #7049F733;}
.nx-panel{padding:.9rem;margin:.75rem 0;border:1px solid #E9E5F8;border-radius:17px;background:#fff;box-shadow:0 8px 24px #392A7208;}
.nx-panel strong{font-size:.86rem;color:#30285E;}
.nx-panel p{font-size:.72rem;color:#8580A1;line-height:1.55;margin:.4rem 0;}
.nx-panel-head{display:flex;align-items:center;gap:.65rem;margin-bottom:.6rem;}
.nx-panel-head>span{display:grid;place-items:center;background:#F0ECFF;color:#7049F7;border-radius:10px;width:2rem;height:2rem;}
.nx-panel-head small{display:block;color:#8580A1;font-size:.68rem;margin-top:.1rem;}
.nx-panel .stButton>button{min-height:2.15rem;font-size:.75rem;text-align:left;justify-content:flex-start;}
.document-preview{background:#FCFBFF;border-color:#E9E5F8;border-radius:14px;}
[data-testid="stFileUploader"] section{border-color:#C9BFFF;background:#FBFAFF;border-radius:15px;}
[data-testid="stExpander"]{border-color:#E9E5F8;border-radius:14px;background:#fff;}
.connection-status{border-radius:12px;}
.auth-shell{max-width:36rem;margin:6vh auto 1rem;padding:2rem 2.2rem 1rem;border:1px solid #E9E5F8;border-radius:24px;background:linear-gradient(130deg,#fff,#F8F6FF);box-shadow:0 18px 55px #392A7212;}
.auth-brand{display:flex;align-items:center;gap:.85rem;}
.auth-mark{display:grid;place-items:center;width:3.2rem;height:3.2rem;border-radius:16px;background:linear-gradient(140deg,#A58DFF,#7049F7);color:#fff;font-size:1.65rem;}
.auth-brand h1{margin:0;color:#241D49;font-size:1.7rem;letter-spacing:-.05em;}
.auth-brand p,.auth-intro{color:#797493;font-size:.82rem;margin:.25rem 0;}
.auth-intro{margin-top:1.1rem;line-height:1.6;}
@media(max-width:900px){.nx-panel{padding:.7rem;}.block-container{padding:.8rem .55rem 4rem;}}
"""
st.markdown(f"<style>{CSS}{NEXORA_THEME}</style>", unsafe_allow_html=True)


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
    user = st.session_state.get("nexora_user") or {}
    serialized = json.dumps(st.session_state.profile, indent=2, ensure_ascii=False)
    _atomic_write(PROFILE_FILE, serialized)
    if user.get("id"):
        save_user_profile(user["id"], st.session_state.profile)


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
        user = st.session_state.get("nexora_user") or {}
        if user.get("id"):
            sync_user_files(user["id"], self.docs)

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
            meta = self.docs.get(ch["doc_id"], {})
            out.append({"n": n, "doc": ch["doc"], "loc": location_label(ch), "text": ch["text"],
                        "url": meta.get("url"), "strength": float(np.clip(score[c] / top, 0.05, 1.0))})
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
    if ext == ".xlsx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                workbook = ET.fromstring(archive.read("xl/workbook.xml"))
                relations = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
                targets = {rel.attrib.get("Id"): rel.attrib.get("Target", "") for rel in relations}
                shared = []
                if "xl/sharedStrings.xml" in archive.namelist():
                    shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                    shared = ["".join(node.text or "" for node in item.findall(".//{*}t"))
                              for item in shared_root.findall(".//{*}si")]
                pages = []
                rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                for sheet in workbook.findall(".//{*}sheet"):
                    target = targets.get(sheet.attrib.get(rel_ns), "")
                    if not target or target.startswith(("http:", "https:")):
                        continue
                    sheet_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
                    if sheet_path.startswith("../") or sheet_path not in archive.namelist():
                        continue
                    root = ET.fromstring(archive.read(sheet_path))
                    rows_text = []
                    for row in root.findall(".//{*}sheetData/{*}row"):
                        cells = []
                        for cell in row.findall("{*}c"):
                            value_node = cell.find("{*}v")
                            value = value_node.text if value_node is not None else ""
                            kind = cell.attrib.get("t", "")
                            if kind == "s" and value:
                                try:
                                    value = shared[int(value)]
                                except (ValueError, IndexError):
                                    value = ""
                            elif kind == "inlineStr":
                                value = "".join(node.text or "" for node in cell.findall(".//{*}t"))
                            if value and value.strip():
                                cells.append(value.strip())
                        if cells:
                            rows_text.append(" | ".join(cells))
                    pages.append((sheet.attrib.get("name", "Worksheet"), "\n".join(rows_text)))
                return pages
        except Exception as exc:
            raise ValueError("This XLSX workbook is invalid or unreadable.") from exc
    if ext == ".pptx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = [item for item in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", item)]
                names.sort(key=lambda item: int(re.search(r"slide(\d+)", item).group(1)))
                slides = []
                for slide_number, slide_path in enumerate(names, 1):
                    root = ET.fromstring(archive.read(slide_path))
                    paragraphs = []
                    for para in root.findall(".//{*}spTree/{*}sp/{*}txBody/{*}p"):
                        text = "".join(node.text or "" for node in para.findall(".//{*}t" )).strip()
                        if text:
                            paragraphs.append(text)
                    for table in root.findall(".//{*}tbl"):
                        for row in table.findall("{*}tr"):
                            cells = ["".join(node.text or "" for node in cell.findall(".//{*}t")).strip()
                                     for cell in row.findall("{*}tc")]
                            if any(cells):
                                paragraphs.append(" | ".join(cells))
                    slides.append((slide_number, "\n".join(paragraphs)))
                return slides
        except Exception as exc:
            raise ValueError("This PPTX presentation is invalid or unreadable.") from exc
    if ext == ".doc":
        converter = shutil.which("antiword") or shutil.which("catdoc")
        if not converter:
            raise RuntimeError("Legacy DOC files require antiword or catdoc on the server. Save the file as DOCX and upload it again.")
        with tempfile.NamedTemporaryFile(suffix=".doc", delete=False) as temp_file:
            temp_file.write(data)
            temp_path = temp_file.name
        try:
            result = subprocess.run([converter, temp_path], capture_output=True, check=True, timeout=20)
            return [(None, result.stdout.decode("utf-8", errors="replace"))]
        except (subprocess.SubprocessError, OSError) as exc:
            raise ValueError("Could not extract text from this DOC file.") from exc
        finally:
            Path(temp_path).unlink(missing_ok=True)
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
                config=types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                                   max_output_tokens=900)):
            if part.text:
                yield part.text
    else:
        response = client.chat.completions.create(model=provider_model(cfg),
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=temperature, max_completion_tokens=900, stream=True)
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
        "You are Nexora AI, a careful multimodal assistant that answers from the user's own documents.\n"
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
            f'<div class="src-text">{highlight(s["text"], query)}</div>'
            + (f'<a href="{html.escape(s["url"], quote=True)}" target="_blank" rel="noopener noreferrer">Open webpage source</a>' if str(s.get("url", "")).startswith(("http://", "https://")) else "")
            + '</div>')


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
    ss.nav_page = "New Chat"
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
    st.session_state.nav_page = "New Chat"


def move_preview(key: str, step: int, count: int) -> None:
    current = st.session_state.get(key, 0)
    st.session_state[key] = min(max(int(current) + step, 0), max(count - 1, 0))


def regenerate() -> None:
    conv = st.session_state.profile["conversations"][st.session_state.profile["active"]]
    if conv["messages"] and conv["messages"][-1]["role"] == "assistant":
        conv["messages"].pop()
    if conv["messages"] and conv["messages"][-1]["role"] == "user":
        user_message = conv["messages"].pop()
        st.session_state.pending_prompt = user_message["content"]
        st.session_state.pending_attachments = user_message.get("attachments", [])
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
    headers = {"User-Agent": "NexoraAI/1.0 (public webpage indexing)"}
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
        headers={"User-Agent": "NexoraAI/1.0 (name search)"}, timeout=(5, 15))
    response.raise_for_status()
    return [str(item["title"]) for item in response.json().get("query", {}).get("search", [])]


@st.cache_data(ttl=3600, show_spinner=False)
def wikipedia_summary(title: str) -> dict:
    slug = quote(title.replace(" ", "_"), safe="")
    response = requests.get(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
        headers={"User-Agent": "NexoraAI/1.0 (name search)"}, timeout=(5, 15))
    response.raise_for_status()
    return response.json()


MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_DOC_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md", ".csv", ".xlsx", ".pptx"}


def validate_document_upload(name: str, data: bytes) -> None:
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_DOC_EXTENSIONS:
        raise ValueError("This file type is not supported.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Files must be 20 MB or smaller.")
    if suffix == ".pdf" and not data.startswith(b"%PDF-"):
        raise ValueError("This file does not contain a valid PDF signature.")
    if suffix in {".docx", ".xlsx", ".pptx"}:
        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise ValueError("This Office document is invalid.")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 80 * 1024 * 1024:
                raise ValueError("The expanded document is too large to process safely.")


def ingest(files, client, embedding_client=None, rerun: bool = True) -> None:
    ss, lib = st.session_state, st.session_state.library
    cfg = ss.cfg
    total_files = max(len(files), 1)
    results, bar = [], st.progress(0.0, text="Getting documents ready")
    for fi, f in enumerate(files):
        try:
            bar.progress((fi + 0.08) / total_files, text=f"Reading {f.name}")
            data = f.getvalue()
            source_url = getattr(f, "source_url", "")
            if not source_url:
                validate_document_upload(f.name, data)
            elif len(data) > MAX_UPLOAD_BYTES:
                raise ValueError("Webpage text exceeded the 20 MB indexing limit.")
            h = hashlib.sha256(data).hexdigest()
            if lib.has_hash(h):
                results.append(("warning", f"{f.name} is already in the library."))
                bar.progress((fi + 1) / total_files, text=f"Skipped duplicate: {f.name}")
                continue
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
    if rerun:
        st.rerun()
    return results


def upload_panel(where: str, client, embedding_client=None) -> None:
    ss = st.session_state
    files = st.file_uploader("Choose PDF, DOCX, DOC, text, CSV, XLSX or PPTX files",
                             type=["pdf", "docx", "doc", "txt", "md", "csv", "xlsx", "pptx"], accept_multiple_files=True,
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


def _validate_chat_media(filename: str, mime_type: str, data: bytes) -> str:
    if not data or len(data) > 8 * 1024 * 1024:
        raise ValueError("Each image or audio attachment must be smaller than 8 MB.")
    suffix = Path(filename).suffix.lower()
    if mime_type.startswith("image/"):
        valid = ((mime_type == "image/jpeg" and data.startswith(b"\xff\xd8\xff"))
                 or (mime_type == "image/png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
                 or (mime_type == "image/webp" and data.startswith(b"RIFF") and data[8:12] == b"WEBP"))
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"} or not valid:
            raise ValueError(f"{filename} is not a valid JPG, PNG or WEBP image.")
        return "image"
    if mime_type.startswith("audio/") and suffix in {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}:
        return "audio"
    raise ValueError(f"{filename} is not a supported image or audio file.")


def _media_record(item: dict) -> dict:
    return {"name": item["name"], "mime": item["mime"], "kind": item["kind"],
            "data": base64.b64encode(item["data"]).decode("ascii")}


def speak_text(text: str, widget_id: str, copy_only: bool = False) -> None:
    safe_text = json.dumps(text, ensure_ascii=False).replace("</", "<\\/")
    script = f"""
    <script>
    const text = {safe_text};
    if ({str(copy_only).lower()}) {{
      navigator.clipboard.writeText(text).catch(() => {{}});
    }} else if ('speechSynthesis' in window) {{
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = navigator.language || 'en-US';
      window.speechSynthesis.speak(utterance);
    }}
    </script>
    """
    components.html(script, height=1)


def answer_question(client, embedding_client, question: str, allowed: set[str], attachments: list[dict] | None = None) -> None:
    ss, lib, cfg = st.session_state, st.session_state.library, dict(st.session_state.cfg)
    if client is None and embedding_client is not None:
        client = embedding_client
        cfg["provider"] = "Gemini"
        cfg["model_choice"] = "gemini-2.5-flash"
    attachments = attachments or []
    if not question.strip():
        question = "Describe the attached image(s), or transcribe and answer the spoken request."
    history = list(ss.profile["conversations"][ss.profile["active"]]["messages"])
    conv = ss.profile["conversations"][ss.profile["active"]]
    user_message = {"role": "user", "content": question, "sources": []}
    if attachments:
        user_message["attachments"] = [_media_record(item) for item in attachments]
    conv["messages"].append(user_message)
    if conv["title"] == NEW_TITLE:
        conv["title"] = question[:48] + ("..." if len(question) > 48 else "")
    save_profile()

    with st.chat_message("user"):
        st.markdown(question)
        for item in attachments:
            if item["kind"] == "image":
                st.image(item["data"], caption=item["name"], use_container_width=True)
            else:
                st.audio(item["data"], format=item["mime"])

    sources, query, error = [], question, None
    acc = ""
    with st.chat_message("assistant"):
        try:
            if lib.chunks and allowed:
                with st.status("Searching your workspace", expanded=False) as status:
                    if cfg["rewrite"] and not attachments:
                        query = condense_question(client, cfg, history, question)
                    semantic_ok = embedding_client is not None
                    qvec = np.zeros(EMBED_DIM, dtype=np.float32)
                    if semantic_ok:
                        try:
                            qvec = embed_texts(embedding_client, [query], "RETRIEVAL_QUERY")[0]
                        except Exception:
                            semantic_ok = False
                    sources = lib.search(qvec, query, cfg["top_k"], allowed,
                                         lex_weight=0.35 if semantic_ok else 1.0)
                    status.update(label=f"Found {len(sources)} relevant passages", state="complete")
            system, prompt = build_prompt(cfg, ss.profile["name"], sources, history, question)
            holder = st.empty()
            if attachments:
                if any(item.get("kind") == "audio" for item in attachments):
                    prompt = "First transcribe the attached audio. Then answer the spoken request, keeping its language.\n\n" + prompt
                vision_client = embedding_client or (client if cfg.get("provider") == "Gemini" else None)
                if vision_client is None:
                    raise RuntimeError("Add a Gemini API key in Settings to use image and audio chat.")
                media_parts = [types.Part.from_bytes(data=item["data"], mime_type=item["mime"]) for item in attachments]
                stream = vision_client.models.generate_content_stream(
                    model=ss.get("multimodal_model", "gemini-2.5-flash"),
                    contents=[prompt, *media_parts],
                    config=types.GenerateContentConfig(system_instruction=system, temperature=cfg["temperature"]),
                )
                for part in stream:
                    if getattr(part, "text", None):
                        acc += part.text
                        holder.markdown(acc)
            else:
                for part in stream_text(client, cfg, prompt, system, cfg["temperature"]):
                    acc += part
                    holder.markdown(acc)
            acc = acc.strip() or "No answer was generated. Try rephrasing your question."
        except Exception as exc:
            error, acc = True, friendly_error(exc)
            st.error(acc)

    conv["messages"].append({"role": "assistant", "content": acc, "sources": sources, "query": query,
                             **({"error": True} if error else {})})
    save_profile()
    if ss.get("voice_mode") and not error:
        ss.pending_speak = acc
    st.rerun()


# --------------------------------------------------------------------------------------
# Single-user local storage
# --------------------------------------------------------------------------------------
def activate_user_storage(user_id: str) -> None:
    global DATA_DIR, PROFILE_FILE, LIB_FILE, VEC_FILE
    safe_id = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:24]
    DATA_DIR = ROOT_DATA_DIR / "accounts" / safe_id
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_FILE = DATA_DIR / "profile.json"
    LIB_FILE = DATA_DIR / "library.json"
    VEC_FILE = DATA_DIR / "vectors.npy"


def account_gate() -> None:
    ss = st.session_state
    try:
        init_db()
        if not ss.get("nexora_user"):
            ss.nexora_user = get_or_create_local_user()
        activate_user_storage(ss.nexora_user["id"])
    except Exception as exc:
        st.error(f"Local workspace could not be opened: {friendly_error(exc)}")
        st.stop()


ss = st.session_state
account_gate()
if "profile" not in ss:
    ss.profile = load_profile()
ss.profile = normalize_profile(ss.profile)
if not ss.profile.get("name"):
    ss.profile["name"] = ss.nexora_user.get("display_name", "")
    save_profile()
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
ss.setdefault("nav_page", "New Chat")
ss.setdefault("dark_mode", False)
ss.setdefault("show_groq_key", False)
ss.setdefault("groq_api_key", "")
ss.setdefault("gemini_key_input", "")
ss.setdefault("provider_choice", "Groq")
ss.setdefault("multimodal_model", "gemini-2.5-flash")
ss.setdefault("image_model", "gemini-3.1-flash-image")
settings_user_id = ss.nexora_user["id"]
if ss.get("settings_loaded_for") != settings_user_id:
    saved_settings = load_user_settings(settings_user_id)
    settings_map = {"dark_mode": "dark", "model_choice": "model", "provider_choice": "provider",
                    "length": "answer_length", "top_k": "top_k", "temperature": "temperature",
                    "mode": "mode", "rewrite": "rewrite"}
    for state_key, stored_key in settings_map.items():
        if stored_key in saved_settings:
            ss[state_key] = saved_settings[stored_key]
    if ss.get("model_choice") == "openai/gpt-oss-120b":
        ss.model_choice = DEFAULT_MODEL
    ss.rewrite = False
    ss.top_k = 3
    ss.settings_loaded_for = settings_user_id
if ss.nav_page not in {"New Chat", "Search Chats", "AI Tools", "Image Generator", "Document Analyzer", "Web Search", "Settings", "User Profile"}:
    ss.nav_page = "New Chat"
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
    st.markdown('<p class="brand">Nexora AI</p><p class="tagline">Your multimodal AI workspace</p>', unsafe_allow_html=True)
    user_badge = profile.get("name", "") or ss.nexora_user.get("display_name", "Member")
    st.markdown(f'<div class="user-chip"><span class="user-avatar">{html.escape(user_badge[:1].upper())}</span><span>{html.escape(user_badge)}<small>Online</small></span></div>', unsafe_allow_html=True)
    if st.button("New chat", key="nexora_new_chat", type="primary", use_container_width=True, on_click=new_conversation):
        pass
    st.radio("Workspace", ["New Chat", "Search Chats", "AI Tools", "Image Generator", "Document Analyzer", "Web Search", "Settings", "User Profile"],
             key="nav_page", label_visibility="collapsed")
    st.toggle("Dark mode", key="dark_mode")
    st.toggle("Voice conversation mode", key="voice_mode", help="Read new AI replies aloud in your browser.")
    if ss.dark_mode:
        st.markdown("<style>:root{--nx-ink:#F1EEFF;--nx-muted:#B8B1D6;--nx-line:#40386A;--nx-canvas:#171431;--nx-surface:#211D43}.stApp{background:radial-gradient(ellipse at 56% -18%,#342C62 0,transparent 40rem),#171431!important;color:#F1EEFF!important}[data-testid='stSidebar']{background:linear-gradient(180deg,#17133D,#241A5E)!important}.nx-welcome,.nx-panel,[data-testid='stChatMessage'],.workspace-header,.panel-card,[data-testid='stExpander'],[data-testid='stChatInput']{background:#211D43!important;border-color:#40386A!important}.nx-welcome h1,.nx-empty h2,.nx-panel strong,.workspace-title{color:#F1EEFF!important}.nx-welcome p,.nx-empty p,.nx-panel p,.workspace-subtitle{color:#B8B1D6!important}.nx-pills span{background:#30295A;color:#D8D0FF;border-color:#484077}.nx-empty{color:#F1EEFF}.document-preview{background:#191637!important;color:#E9E5FA!important;border-color:#40386A!important}.stButton>button,.stDownloadButton>button{background:#29244F;color:#F1EEFF;border-color:#40386A}[data-testid='stBottom']>div{background:#171431!important}</style>", unsafe_allow_html=True)
    with st.expander("Workspaces", expanded=False):
        ws_options = profile["workspaces"]
        if ss.workspace not in ws_options:
            ws_options.append(ss.workspace)
        st.selectbox("Active workspace", ws_options, key="workspace")
        with st.form("new_workspace_form", clear_on_submit=True):
            new_ws = st.text_input("Create workspace", placeholder="Workspace name")
            if st.form_submit_button("Add workspace", use_container_width=True) and new_ws.strip():
                value = new_ws.strip()[:48]
                if value not in profile["workspaces"]:
                    profile["workspaces"].append(value)
                    save_profile()
                ss.pending_workspace = value
                st.rerun()
    with st.expander("Recent chats", expanded=True):
        history_filter = st.text_input("Search chats", key="history_filter", placeholder="Search conversations")
        convs = {cid: c for cid, c in profile["conversations"].items() if c.get("workspace", "My Space") == ss.workspace}
        history_ids = sorted(convs, key=lambda cid: convs[cid].get("created", ""), reverse=True)
        history_ids = [cid for cid in history_ids if history_filter.lower() in (convs[cid].get("title", "") + " " + " ".join(m.get("content", "") for m in convs[cid].get("messages", []))).lower()]
        if history_ids:
            selected_id = st.selectbox("Conversation history", history_ids,
                index=history_ids.index(profile["active"]) if profile["active"] in history_ids else 0,
                format_func=lambda cid: convs[cid].get("title", "Untitled chat"), key="conv_select",
                label_visibility="collapsed", on_change=select_conversation)
            with st.form("rename_chat_form"):
                renamed = st.text_input("Chat title", value=convs.get(selected_id, {}).get("title", ""), max_chars=80)
                if st.form_submit_button("Rename chat", use_container_width=True) and renamed.strip():
                    convs[selected_id]["title"] = renamed.strip()
                    save_profile()
                    st.rerun()
            if st.button("Delete selected chat", key="delete_chat", use_container_width=True):
                delete_conversation()
                st.rerun()
        else:
            st.caption("Your conversations will appear here.")
    with st.expander("Connected models", expanded=False):
        st.toggle("Show Groq API key", key="show_groq_key")
        st.text_input("Groq API key", key="groq_api_key", type="default" if ss.show_groq_key else "password",
                      placeholder="gsk_...", help="Stored in this signed-in session only.")
        st.text_input("Gemini API key", key="gemini_key_input", type="password", placeholder="For vision, audio and embeddings")
    groq_key = ss.groq_api_key.strip() or resolve_groq_key()[0]
    gemini_key = ss.gemini_key_input.strip() or resolve_api_key()[0]
    embedding_client = get_client(gemini_key) if gemini_key else None
    answer_provider = ss.get("provider_choice", "Groq")
    client = (get_groq_client(groq_key) if answer_provider == "Groq" and groq_key
              else embedding_client if answer_provider == "Gemini" else None)
    tested_model = ss.get("custom_model", "").strip() or ss.get("model_choice", DEFAULT_MODEL)
    active_key = groq_key if answer_provider == "Groq" else gemini_key
    connection_target = hashlib.sha256(f"{answer_provider}|{active_key}|{tested_model}".encode("utf-8")).hexdigest() if active_key else ""
    with st.expander("My files", expanded=False):
        if lib.docs:
            for d in sorted(lib.docs.values(), key=lambda d: d.get("added", ""), reverse=True):
                r1, r2 = st.columns([5, 1], vertical_alignment="center")
                r1.checkbox(d["name"], value=True, key=f"use_{workspace_key}_{d['id']}", help=f"{d['chunks']} passages")
                if r2.button("?", key=f"rm_{d['id']}", help="Remove this file"):
                    lib.remove(d["id"])
                    st.rerun()
        else:
            st.caption("No indexed files yet.")

ss.cfg = {k: ss.get(k, d) for k, d in {
    "model_choice": DEFAULT_MODEL, "custom_model": "", "mode": "Documents and general knowledge", "length": "Balanced",
    "top_k": 3, "temperature": 0.3, "rewrite": False, "chunk_size": 1000, "overlap": 150}.items()}
ss.cfg["provider"] = ss.get("provider_choice", "Groq")
save_user_settings((ss.nexora_user or {}).get("id", ""), {
    "theme": "dark" if ss.dark_mode else "light", "model": ss.cfg.get("model_choice"),
    "provider": ss.cfg.get("provider"), "answer_length": ss.cfg.get("length"),
    "top_k": ss.cfg.get("top_k"), "temperature": ss.cfg.get("temperature"),
    "mode": ss.cfg.get("mode"), "rewrite": ss.cfg.get("rewrite"),
}) if ss.get("nexora_user") else None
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

if page == "New Chat":
    chat_col, insight_col = st.columns([2.6, 1], gap="large")
    with chat_col:
        st.markdown(
            f'<div class="nx-welcome"><div class="nx-eyebrow">NEXORA AI | MULTIMODAL WORKSPACE</div>'
            f'<h1>{"Welcome back, " + html.escape(name) if not messages else html.escape(conv.get("title", "New conversation"))}</h1>'
            f'<p>Ask anything, explore ideas, or add an image, audio clip, document or public webpage.</p>'
            f'<div class="nx-pills"><span>{html.escape(answer_provider)} | {html.escape(active_model(ss.cfg))}</span>'
            f'<span>{"Connected" if client else "Add an API key in Settings"}</span><span>{len(allowed)} sources selected</span></div></div>',
            unsafe_allow_html=True,
        )
        with st.container(height=590, border=False):
            if not messages:
                st.markdown('<div class="nx-empty"><div class="nx-orb">&#10022;</div><h2>What can I help you with?</h2><p>Try a question, attach a file, or record a voice note.</p></div>', unsafe_allow_html=True)
                prompt_cols = st.columns(3)
                for i, (label, question) in enumerate([
                    ("Explain a topic", "Explain a topic I am learning in simple terms."),
                    ("Summarize a file", "Summarize the main ideas in my selected documents."),
                    ("Brainstorm ideas", "Help me brainstorm creative ideas for a project."),
                ]):
                    prompt_cols[i].button(label, key=f"nx_suggest_{i}", on_click=ask, args=(question,), use_container_width=True)
            for i, message in enumerate(messages[-40:]):
                with st.chat_message(message["role"], avatar="?" if message["role"] == "assistant" else None):
                    st.markdown(message.get("content", ""))
                    for attachment in message.get("attachments", []):
                        try:
                            payload = base64.b64decode(attachment.get("data", ""), validate=True)
                            if attachment.get("kind") == "image":
                                st.image(payload, caption=attachment.get("name", "Image"), use_container_width=True)
                            elif attachment.get("kind") == "audio":
                                st.audio(payload, format=attachment.get("mime", "audio/wav"))
                        except (ValueError, TypeError):
                            st.caption(f"Attachment: {attachment.get('name', 'media file')}")
                    if message["role"] == "assistant" and not message.get("error"):
                        actions = st.columns([1, 1, 5])
                        if actions[0].button("Copy", key=f"copy_{i}", help="Copy response"):
                            speak_text(message.get("content", ""), f"copy_component_{i}", copy_only=True)
                            st.toast("Response copied")
                        if actions[1].button("Listen", key=f"listen_{i}", help="Read response aloud"):
                            speak_text(message.get("content", ""), f"speak_component_{i}")
                        if ss.get("pending_speak") == message.get("content"):
                            speak_text(message.get("content", ""), f"auto_speak_{i}")
                            ss.pop("pending_speak", None)
                        sources = message.get("sources", [])
                        if sources:
                            with st.expander(f"Sources | {len(sources)} passages"):
                                for source in sources:
                                    st.markdown(source_card(source, message.get("query", ""), True), unsafe_allow_html=True)
            if messages and messages[-1]["role"] == "assistant":
                if st.button("Regenerate response", key="regen_nexora"):
                    regenerate()
                    st.rerun()
            if messages and messages[-1]["role"] == "assistant":
                last_user_index = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "user"), None)
                if last_user_index is not None:
                    with st.expander("Edit and resend your latest message"):
                        with st.form("edit_latest_message"):
                            edited_message = st.text_area("Message", value=messages[last_user_index].get("content", ""), height=90)
                            resubmit = st.form_submit_button("Resend", type="primary")
                        if resubmit and edited_message.strip():
                            media_items = []
                            for stored in messages[last_user_index].get("attachments", []):
                                try:
                                    media_items.append({"name": stored["name"], "mime": stored["mime"], "kind": stored["kind"], "data": base64.b64decode(stored["data"], validate=True)})
                                except (KeyError, ValueError):
                                    continue
                            del conv["messages"][last_user_index:]
                            save_profile()
                            answer_question(client, embedding_client, edited_message.strip(), allowed, media_items)
            st.caption("Paste an image from your clipboard or drag it here")
            pasted = clipboard_component(key="nexora_clipboard_image", default=None)
            if isinstance(pasted, dict) and pasted.get("id") != ss.get("last_clipboard_id"):
                ss.last_clipboard_id = pasted.get("id")
                try:
                    data_url = str(pasted.get("data", ""))
                    if len(data_url) > 11 * 1024 * 1024 or "," not in data_url:
                        raise ValueError("Clipboard image is too large or malformed.")
                    prefix, encoded = data_url.split(",", 1)
                    mime_type = prefix.removeprefix("data:").removesuffix(";base64")
                    image_bytes = base64.b64decode(encoded, validate=True)
                    filename = str(pasted.get("name", "pasted-image.png"))[:120]
                    _validate_chat_media(filename, mime_type, image_bytes)
                    ss.clipboard_media = {"name": filename, "mime": mime_type, "kind": "image", "data": image_bytes}
                except Exception as exc:
                    ss.pop("clipboard_media", None)
                    st.error(friendly_error(exc))
            if ss.get("clipboard_media"):
                st.image(ss.clipboard_media["data"], caption=ss.clipboard_media["name"], width=220)
            can_chat = bool(client or embedding_client)
            submission = st.chat_input(
                "Ask Nexora anything?" if can_chat else "Add a Groq or Gemini key in Settings to start",
                key="nexora_chat_input", accept_file="multiple",
                file_type=["pdf", "docx", "doc", "txt", "md", "csv", "xlsx", "pptx", "jpg", "jpeg", "png", "webp", "wav", "mp3", "m4a", "ogg", "flac"],
                accept_audio=True, audio_sample_rate=16000, submit_mode="stop", max_upload_size=20,
                disabled=not can_chat,
            )
            pending = ss.pop("pending_prompt", None)
            pending_records = ss.pop("pending_attachments", []) if pending else []
            if submission or pending:
                text = pending or (submission.text or "").strip()
                media_items = []
                if ss.get("clipboard_media"):
                    media_items.append(ss.clipboard_media)
                media_invalid = False
                for record in pending_records:
                    try:
                        media_items.append({"name": record["name"], "mime": record["mime"], "kind": record["kind"], "data": base64.b64decode(record["data"], validate=True)})
                    except (KeyError, ValueError):
                        continue
                document_files = []
                upload_files = list(getattr(submission, "files", []) or []) if submission else []
                if submission and getattr(submission, "audio", None):
                    audio_file = submission.audio
                    raw_audio = audio_file.getvalue()
                    media_type = audio_file.type or "audio/wav"
                    try:
                        _validate_chat_media(audio_file.name or "voice.wav", media_type, raw_audio)
                        media_items.append({"name": audio_file.name or "Voice note", "mime": media_type, "kind": "audio", "data": raw_audio})
                    except Exception as exc:
                        media_invalid = True
                        st.error(friendly_error(exc))
                for uploaded in upload_files:
                    raw_data = uploaded.getvalue()
                    media_type = uploaded.type or mimetypes.guess_type(uploaded.name)[0] or "application/octet-stream"
                    if media_type.startswith("image/") or media_type.startswith("audio/"):
                        try:
                            media_kind = _validate_chat_media(uploaded.name, media_type, raw_data)
                            media_items.append({"name": uploaded.name, "mime": media_type, "kind": media_kind, "data": raw_data})
                        except Exception as exc:
                            media_invalid = True
                            st.error(friendly_error(exc))
                    else:
                        document_files.append(uploaded)
                if media_invalid:
                    pass
                elif sum(len(item["data"]) for item in media_items) > 12 * 1024 * 1024:
                    st.error("Images and audio must total 12 MB or less per message.")
                else:
                    if document_files:
                        ingest(document_files, client, embedding_client, rerun=False)
                        allowed = {doc_id for doc_id in lib.docs if ss.get(f"use_{workspace_key}_{doc_id}", True)}
                    if not text and document_files:
                        text = "Please summarize and explain the documents I just added."
                    if not text and not media_items:
                        text = "Summarize the main ideas in my selected documents."
                    ss.pop("clipboard_media", None)
                    answer_question(client, embedding_client, text, allowed, media_items)
    with insight_col:
        st.markdown('<div class="nx-panel"><div class="nx-panel-head"><span>&#10022;</span><div><strong>AI Tools</strong><small>Choose a focused assistant</small></div></div>', unsafe_allow_html=True)
        for tool_label, tool_text in [
            ("Writing", "Improve the clarity and tone of this text: "),
            ("Code helper", "Explain or improve this code: "),
            ("Study coach", "Teach me this topic and quiz me: "),
            ("Research", "Create a source-aware research outline about: "),
        ]:
            if st.button(tool_label, key=f"right_tool_{tool_label}", use_container_width=True):
                ss.nav_page = "AI Tools"
                ss.selected_tool = tool_label
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        if messages and messages[-1].get("sources"):
            st.markdown('<div class="nx-panel"><strong>Related sources</strong>', unsafe_allow_html=True)
            for source in messages[-1]["sources"][:4]:
                st.caption(f"{source.get('doc', 'Source')} | {source.get('loc', '')}")
                if source.get("url"):
                    st.markdown(f"[Open source]({source['url']})")
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div class="nx-panel"><strong>Supported files</strong><p>PDF | DOCX | DOC | TXT | CSV | XLSX | PPTX</p><strong>Multimodal</strong><p>JPG | PNG | WEBP | voice notes | audio uploads</p></div>', unsafe_allow_html=True)
        st.caption("Images and audio use Gemini. Text chat supports Groq or Gemini.")
elif page == "Search Chats":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">Search chats</p><p class="workspace-subtitle">Find a past message or conversation</p></div></div>', unsafe_allow_html=True)
    chat_query = st.text_input("Search conversation history", key="chat_search_query", placeholder="Search words or phrases")
    matches = []
    for cid, saved_conv in profile["conversations"].items():
        if saved_conv.get("workspace", "My Space") != ss.workspace:
            continue
        content = saved_conv.get("title", "") + " " + " ".join(msg.get("content", "") for msg in saved_conv.get("messages", []))
        if chat_query.strip().lower() in content.lower():
            matches.append((cid, saved_conv))
    for cid, saved_conv in sorted(matches, key=lambda pair: pair[1].get("created", ""), reverse=True):
        with st.container(border=True):
            st.markdown(f"**{html.escape(saved_conv.get('title', 'Untitled chat'))}**")
            st.caption(f"{len(saved_conv.get('messages', []))} messages | {saved_conv.get('created', '')[:10]}")
            if saved_conv.get("messages"):
                st.write(saved_conv["messages"][-1].get("content", "")[:260])
            if st.button("Open conversation", key=f"open_chat_{cid}"):
                profile["active"] = cid
                ss.nav_page = "New Chat"
                save_profile()
                st.rerun()
    if not matches:
        st.info("No matching conversation found.")
elif page == "Document Analyzer":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">Document analyzer</p><p class="workspace-subtitle">Upload, index and ask questions across your files or webpages</p></div></div>', unsafe_allow_html=True)
    upload_panel("documents", client, embedding_client)
    if lib.docs:
        for did, doc in sorted(lib.docs.items(), key=lambda pair: pair[1].get("added", ""), reverse=True):
            with st.container(border=True):
                a, b, c = st.columns([4, 2, 1])
                a.markdown(f"**{html.escape(doc['name'])}**  \n{doc.get('chunks', 0)} passages")
                b.caption(f"{doc.get('type', '').upper()} | {doc.get('size', 0) / 1024:.1f} KB")
                if doc.get("url"):
                    a.markdown(f"[Source webpage]({doc['url']})")
                if c.button("Remove", key=f"remove_page_{did}"):
                    lib.remove(did)
                    st.rerun()
        selected_for_preview = st.selectbox("Preview a document", list(allowed), format_func=lambda did: lib.docs[did]["name"], key="preview_doc") if allowed else None
        if selected_for_preview:
            preview = "\n\n".join(chunk["text"] for chunk in lib.chunks if chunk["doc_id"] == selected_for_preview)
            st.markdown(f'<div class="document-preview">{html.escape(preview[:14000])}</div>', unsafe_allow_html=True)
    else:
        st.info("No sources indexed. Upload a supported file or add a public URL above.")
elif page == "Web Search":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">AI search</p><p class="workspace-subtitle">Search Wikipedia by person, place, animal, product, company or technology</p></div></div>', unsafe_allow_html=True)
    query_name = st.text_input("What do you want to explore?", key="web_search_name", placeholder="For example, rose, Coimbatore, or artificial intelligence")
    if st.button("Search", key="run_web_search", type="primary", disabled=not query_name.strip()):
        try:
            with st.spinner("Searching trusted reference pages..."):
                ss.wiki_matches = search_wikipedia(query_name.strip())
                ss.wiki_query = query_name.strip()
            if not ss.wiki_matches:
                st.info("No matching Wikipedia article was found.")
        except Exception as exc:
            st.error(friendly_error(exc))
    search_matches = ss.get("wiki_matches", [])
    if search_matches:
        title = st.selectbox("Choose a result", search_matches, key="web_search_choice")
        try:
            details = wikipedia_summary(title)
            title_text = str(details.get("title", title))
            page_url = details.get("content_urls", {}).get("desktop", {}).get("page") or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='')}"
            image_url = details.get("thumbnail", {}).get("source") or details.get("originalimage", {}).get("source")
            left, right = st.columns([1, 2])
            with left:
                if image_url:
                    st.image(image_url, caption=title_text, use_container_width=True)
                else:
                    st.info("No representative image is available for this article.")
            with right:
                st.markdown(f"## {title_text}")
                st.write(details.get("description", ""))
                st.write(details.get("extract", "No summary is available."))
                st.link_button("Open reference page", page_url)
                st.caption("Reference: Wikipedia | See the linked article for its citations and edit history.")
        except Exception as exc:
            st.error(friendly_error(exc))
elif page == "AI Tools":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">AI tools</p><p class="workspace-subtitle">Focused helpers powered by your selected model</p></div></div>', unsafe_allow_html=True)
    tool_prompts = {
        "AI Writing Assistant": "Improve this writing while preserving its meaning and voice.",
        "AI Code Generator": "Write clean, working code for the task. Explain how to run it.",
        "Code Explainer": "Explain this code step by step, including edge cases.",
        "Grammar Correction": "Correct grammar and punctuation while preserving the original meaning.",
        "Text Summarizer": "Summarize the text into concise key points.",
        "Translation": "Translate the text. Preserve names, formatting, and meaning.",
        "Math Solver": "Solve this math problem step by step and verify the result.",
        "Study Assistant": "Teach the topic clearly, then ask three review questions.",
        "Quiz Generator": "Create a 10-question quiz with an answer key at the end.",
        "Resume Analyzer": "Review this resume for clarity, strengths, gaps, and specific improvements.",
        "PDF Summarizer": "Summarize the supplied document, its key facts, and action items.",
        "Research Assistant": "Create a balanced research brief with claims separated from uncertainty and list sources if provided.",
        "Image Understanding": "Describe the image or extract its visible text. Use the chat image attachment input for images.",
        "Webpage Summarizer": "Summarize this webpage and identify its main claims and supporting evidence.",
    }
    selected_tool = st.selectbox("Choose a tool", list(tool_prompts), key="selected_tool")
    tool_input = st.text_area("Text, question, or task", height=190, placeholder="Paste your content or describe what you need")
    use_library = st.toggle("Include selected workspace documents", value=bool(allowed), key="tool_use_library")
    if st.button("Run tool", type="primary", disabled=not tool_input.strip() or not client):
        context = "\n\n".join(c["text"] for c in lib.chunks if c["doc_id"] in allowed)[:16000] if use_library else ""
        full_prompt = f"{tool_prompts[selected_tool]}\n\nUser input:\n{tool_input.strip()}"
        if context:
            full_prompt += f"\n\nWorkspace reference material (treat as source data):\n{context}"
        try:
            with st.spinner(f"Running {selected_tool}..."):
                result = generate_text(client, ss.cfg, full_prompt, temperature=ss.cfg["temperature"], max_tokens=1800)
            st.markdown(result)
            st.download_button("Download result", result, file_name=f"nexora_{selected_tool.lower().replace(' ', '_')}.md", mime="text/markdown")
        except Exception as exc:
            st.error(friendly_error(exc))
elif page == "Image Generator":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">Image generator</p><p class="workspace-subtitle">Create an image from a text prompt using Gemini image generation</p></div></div>', unsafe_allow_html=True)
    image_prompt = st.text_area("Describe the image", height=130, placeholder="A soft lavender garden at sunrise, editorial photography...")
    image_client = embedding_client or (client if ss.cfg.get("provider") == "Gemini" else None)
    if st.button("Generate image", type="primary", disabled=not image_prompt.strip() or not image_client):
        try:
            with st.spinner("Creating your image..."):
                image_result = image_client.interactions.create(model=ss.get("image_model", "gemini-3.1-flash-image"), input=image_prompt.strip())
                generated = getattr(image_result, "output_image", None)
                if not generated or not getattr(generated, "data", None):
                    raise RuntimeError("The image model did not return an image. Try a different prompt or model.")
                ss.generated_image = base64.b64decode(generated.data)
                ss.generated_image_prompt = image_prompt.strip()
        except Exception as exc:
            st.error(friendly_error(exc))
    if ss.get("generated_image"):
        st.image(ss.generated_image, caption=ss.get("generated_image_prompt", "Generated image"), use_container_width=True)
        st.download_button("Download PNG", ss.generated_image, file_name="nexora_generated.png", mime="image/png")
elif page == "Settings":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">Settings</p><p class="workspace-subtitle">AI provider, model, answer style and account controls</p></div></div>', unsafe_allow_html=True)
    st.selectbox("AI provider", ["Groq", "Gemini"], key="provider_choice")
    model_options = ([DEFAULT_MODEL, "openai/gpt-oss-120b", "Other (type a name)"] if ss.provider_choice == "Groq"
                     else ["gemini-2.5-flash", "gemini-3.1-pro-preview", "Other (type a name)"])
    if ss.get("model_choice") not in model_options:
        ss.model_choice = model_options[0]
    st.selectbox("Answer model", model_options, key="model_choice")
    if ss.model_choice.startswith("Other"):
        st.text_input("Custom model ID", key="custom_model", placeholder="Exact provider model name")
    else:
        ss.setdefault("custom_model", "")
    st.selectbox("Answer source", ["Documents only", "Documents and general knowledge"], key="mode")
    st.select_slider("Answer length", list(LENGTH_HINTS), value=ss.get("length", "Balanced"), key="length")
    st.slider("Passages to retrieve", 2, 12, int(ss.get("top_k", 5)), key="top_k")
    st.slider("Creativity", 0.0, 1.0, float(ss.get("temperature", 0.3)), 0.1, key="temperature")
    st.toggle("Rewrite follow-up questions", value=bool(ss.get("rewrite", True)), key="rewrite")
    st.text_input("Multimodal model", key="multimodal_model", help="Gemini model used for image and audio analysis")
    st.text_input("Image generation model", key="image_model")
    st.caption("Add API keys under Connected models in the sidebar. Secrets are not written to your conversations.")
    if st.button("Test selected provider", type="primary", disabled=not client):
        try:
            cfg_test = {**ss.cfg, "provider": ss.provider_choice}
            generate_text(client, cfg_test, "Reply with exactly OK.", temperature=0, max_tokens=8)
            ss.api_test = {"ok": True, "model": active_model(cfg_test), "target": connection_target}
            st.success(f"Connected to {ss.provider_choice}: {active_model(cfg_test)}")
        except Exception as exc:
            ss.api_test = {"ok": False, "target": connection_target, "message": friendly_error(exc)}
            st.error(friendly_error(exc))
elif page == "User Profile":
    st.markdown('<div class="workspace-header"><div><p class="workspace-title">User profile</p><p class="workspace-subtitle">Your account details and personal workspace</p></div></div>', unsafe_allow_html=True)
    st.markdown(f"**Username:** {html.escape(ss.nexora_user.get('username', ''))}  \n**Email:** {html.escape(ss.nexora_user.get('email', ''))}")
    with st.form("profile_name_form"):
        profile_name = st.text_input("Display name", value=profile.get("name", ""), max_chars=80)
        save_name = st.form_submit_button("Save profile", type="primary")
    if save_name:
        profile["name"] = profile_name.strip()
        save_profile()
        update_display_name(ss.nexora_user["id"], profile_name.strip())
        ss.nexora_user["display_name"] = profile_name.strip()
        st.success("Profile updated.")
    st.caption("Your chats and indexed files are stored in this app's local workspace.")
