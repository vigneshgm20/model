from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import sys
import os
import socket
import httpx
import asyncio
import re
from functools import lru_cache

# NOTE: socket.setdefaulttimeout(10) REMOVED -> no global socket timeout.

import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ================= PATH FIX =================
if getattr(sys, "frozen", False):
    BASE_DIR = sys._MEIPASS
    PROJECT_ROOT = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(BASE_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import threading
import time
import json
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from dotenv import load_dotenv
import openai
from openai import OpenAI, AsyncOpenAI
import html

from app.audio.mic_stt import start_mic_stt, get_mic_status, reset_mic_stt_dedup
from app.audio.system_stt import (
    start_system_stt,
    get_system_status,
    reset_dedup_state as reset_system_stt_dedup,
)
from app.shared.state import state
from app.db.connection import init_db, get_db
from app.db.session_repo import create_session, get_all_sessions, get_session, delete_session
from app.db.qa_repo import save_message, get_recent_history

load_dotenv()

app = FastAPI()
app.mount("/static", StaticFiles(directory="app/web"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ================= HTTP CLIENTS (ALWAYS-ALIVE, NO TIMEOUT) =================
def _keepalive_socket_options():
    """TCP keep-alive so the OS keeps the Google connection alive and detects dead sockets."""
    opts = [
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
    ]
    for name, val in (("TCP_KEEPIDLE", 10), ("TCP_KEEPINTVL", 5), ("TCP_KEEPCNT", 6)):
        if hasattr(socket, name):
            opts.append((socket.IPPROTO_TCP, getattr(socket, name), val))
    return opts


_NO_TIMEOUT = httpx.Timeout(None)
_LIMITS = httpx.Limits(
    max_keepalive_connections=20,
    max_connections=40,
    keepalive_expiry=None,          # never expire idle connections
)

import importlib.util

_HTTP2 = importlib.util.find_spec("h2") is not None

http_client = httpx.Client(
    timeout=_NO_TIMEOUT,
    limits=_LIMITS,
    transport=httpx.HTTPTransport(
        limits=_LIMITS,
        retries=3,
        socket_options=_keepalive_socket_options(),
    ),
)
async_http = httpx.AsyncClient(
    timeout=_NO_TIMEOUT,
    limits=_LIMITS,
    transport=httpx.AsyncHTTPTransport(
        limits=_LIMITS,
        retries=3,
        http2=_HTTP2,
        socket_options=_keepalive_socket_options(),
    ),
)

# ================= GEMINI =================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

DEPLOYMENT = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
VISION_DEPLOYMENT = os.getenv("GEMINI_VISION_MODEL", DEPLOYMENT)
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "")      # optional faster backup model
REASONING_EFFORT = os.getenv("GEMINI_REASONING_EFFORT", "none")
# RACE: if the main model sends no token within HEDGE_MS milliseconds, the SAME request is
# also sent to GEMINI_FALLBACK_MODEL and whichever answers first is shown. 0 = race off.
# CHANGED: default 1200 -> 600 so the backup starts before the 1-second target is missed.
HEDGE_MS = int(os.getenv("HEDGE_MS", "600"))
# Timeouts are disabled. These env vars are kept only so old .env files don't break.
FIRST_TOKEN_TIMEOUT = None
VISION_FIRST_TOKEN_TIMEOUT = None
ENABLE_OCR_FALLBACK = os.getenv("ENABLE_OCR_FALLBACK", "0") == "1"
DEBUG_SCREENSHOT = os.getenv("DEBUG_SCREENSHOT", "0") == "1"

# SINGLE ANSWER MODE: a long STT question is NEVER split. One transcript = one combined answer.
# Set SINGLE_ANSWER_MODE=0 in .env only if you want the old multi-question split back.
SINGLE_ANSWER_MODE = os.getenv("SINGLE_ANSWER_MODE", "1") == "1"

# sync client kept for OCR fallback / vision endpoint / warm-ups
client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url=GEMINI_BASE_URL,
    http_client=http_client,
    timeout=None,
    max_retries=2
)
# hot-path async client
aclient = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url=GEMINI_BASE_URL,
    http_client=async_http,
    timeout=None,
    max_retries=0
)

speech_config = None

try:
    init_db()
    print("[OK] Database initialized")
except Exception as e:
    print(f"[WARN] Database warning: {e}")

current_session_id = None
session_data = {
    'company': '',
    'job_description': '',
    'resume_text': '',
    'extra_context': ''
}

_last_processed_mic_text = ""
_last_processed_system_text = ""
_last_processed_time = 0
state.speech_config = speech_config


# ==================================================================
# ============ DEDUP GUARD =========================================
# ==================================================================
_seen_request_ids = set()
_seen_request_ids_lock = threading.Lock()
_SEEN_REQUEST_IDS_MAX = 500


def _claim_request_id(request_id: str) -> bool:
    if not request_id:
        return True
    with _seen_request_ids_lock:
        if request_id in _seen_request_ids:
            return False
        _seen_request_ids.add(request_id)
        if len(_seen_request_ids) > _SEEN_REQUEST_IDS_MAX:
            for _ in range(_SEEN_REQUEST_IDS_MAX // 2):
                _seen_request_ids.pop()
        return True


# ==================================================================
# ============ COMMON WORDS / STOP WORDS ===========================
# ==================================================================
_COMMON_WORDS = {
    "junk", "file", "files", "folder", "folders", "directory",
    "document", "documents", "record", "records", "data",
    "database", "table", "column", "row", "cache", "log", "logs",
    "backup", "archive", "temp", "temporary", "delete", "remove",
    "clean", "cleanup", "purge", "trash", "upload", "download",
    "transfer", "copy", "move", "size", "format", "parse", "read",
    "write", "open", "close", "path", "name", "extension", "type",
    "content", "metadata",
    "function", "variable", "class", "object", "method",
    "loop", "array", "list", "dictionary", "string", "integer",
    "boolean", "null", "return", "input", "output", "parameter",
    "argument", "error", "exception", "debug", "test", "code",
    "program", "script", "module", "package", "import", "export",
    "async", "await", "thread", "process", "memory", "stack",
    "heap", "index", "key", "value", "query", "result",
    "response", "request",
    "model", "prompt", "token", "context", "chunk", "chunks",
    "vector", "embedding", "embeddings", "search", "retrieval",
    "answer", "question", "latency", "accuracy",
    "pipeline", "service", "server", "client", "endpoint",
    "microservice", "container", "deploy", "deployment", "cloud",
    "chunking", "reranking", "hallucination", "fine", "tuning",
    "training", "inference", "agent", "agents", "tool", "tools",
    "routing", "guardrail", "guardrails", "evaluation", "metrics",
}

_STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do",
    "does", "did", "will", "would", "can", "could", "should",
    "may", "might", "must", "shall", "to", "of", "in", "on",
    "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above",
    "below", "from", "up", "down", "out", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "just",
    "also", "as", "if", "because", "while", "this", "that",
    "these", "those", "i", "me", "my", "we", "our", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them",
    "their", "what", "which", "who", "whom", "whose", "am",
}

_STT_FIXED_UNAMBIGUOUS = [
    (re.compile(r'\blang\s*chain\s*graph\b', re.IGNORECASE), 'LangGraph'),
    (re.compile(r'\blang\s*graph\b', re.IGNORECASE), 'LangGraph'),
    (re.compile(r'\bland\s*graph\b', re.IGNORECASE), 'LangGraph'),
    (re.compile(r'\blang\s*chain\b', re.IGNORECASE), 'LangChain'),
    (re.compile(r'\blang\s*smith\b', re.IGNORECASE), 'LangSmith'),
    (re.compile(r'\b(pie|pain|pine)\s*cone\b', re.IGNORECASE), 'Pinecone'),
    (re.compile(r'\bchroma\s*(db|dee\s*bee)\b', re.IGNORECASE), 'ChromaDB'),
    (re.compile(r'\b(q|cue)\s*drant\b', re.IGNORECASE), 'Qdrant'),
    (re.compile(r'\bweav\s*e\s*ate\b', re.IGNORECASE), 'Weaviate'),
    (re.compile(r'\bmil\s*vus\b', re.IGNORECASE), 'Milvus'),
    (re.compile(r'\bfay\s*iss\b', re.IGNORECASE), 'FAISS'),
    (re.compile(r'\bfast\s*api\b', re.IGNORECASE), 'FastAPI'),
    (re.compile(r'\bragas\b', re.IGNORECASE), 'RAGAS'),
    (re.compile(r'\brag\s*as\b', re.IGNORECASE), 'RAGAS'),
    (re.compile(r'\bbm\s*25\b', re.IGNORECASE), 'BM25'),
    (re.compile(r'\bell\s*(ell\s*)?em\b', re.IGNORECASE), 'LLM'),
    (re.compile(r'\bem\s*see\s*pee\b', re.IGNORECASE), 'MCP'),
    (re.compile(r'\bazure\s*open\s*ai\b', re.IGNORECASE), 'Azure OpenAI'),
    (re.compile(r'\bgpt[\s\-]*4\b', re.IGNORECASE), 'GPT-4'),
    (re.compile(r'\bgpt[\s\-]*four\b', re.IGNORECASE), 'GPT-4'),
    (re.compile(r'\bvector\s*data\s*base\b', re.IGNORECASE), 'vector database'),
    (re.compile(r'\bchunkin(g)?\b', re.IGNORECASE), 'chunking'),
    (re.compile(r'\brerankin(g)?\b', re.IGNORECASE), 'reranking'),
    (re.compile(r'\bhallucinat(e|ing|ion)\b', re.IGNORECASE), 'hallucination'),
    (re.compile(r'\bfine\s*tuning\b', re.IGNORECASE), 'fine-tuning'),
    (re.compile(r'\bembeddins?\b', re.IGNORECASE), 'embeddings'),
    (re.compile(r'\bsemantic\s*serch\b', re.IGNORECASE), 'semantic search'),
    (re.compile(r'\bhybrid\s*serch\b', re.IGNORECASE), 'hybrid search'),
    (re.compile(r'\bjuck\s+file\b', re.IGNORECASE), 'junk file'),
    (re.compile(r'\bdelte\b', re.IGNORECASE), 'delete'),
    # ---- extra STT fixes (live-session mistakes) ----
    (re.compile(r'\bp\s*i\s*f\s*t\b', re.IGNORECASE), 'PEFT'),
    (re.compile(r'\bp\s*e\s*f\s*t\b', re.IGNORECASE), 'PEFT'),
    (re.compile(r'\bgit\s*hub\s*actions?\b', re.IGNORECASE), 'GitHub Actions'),
    (re.compile(r'\bgit\s*actions?\b', re.IGNORECASE), 'GitHub Actions'),
    (re.compile(r'\bopen\s*search\b', re.IGNORECASE), 'OpenSearch'),
    (re.compile(r'\belastic\s*search\b', re.IGNORECASE), 'Elasticsearch'),
    (re.compile(r'\b(kuber\s*netes|cooper\s*netes|cuber\s*netes)\b', re.IGNORECASE), 'Kubernetes'),
    (re.compile(r'\b(pie|py)\s*dantic\b', re.IGNORECASE), 'Pydantic'),
    (re.compile(r'\bpro\s*meth\s*e?\s*us\b', re.IGNORECASE), 'Prometheus'),
    # ---- NEW STT fixes (from the real interview transcripts) ----
    (re.compile(r'\bcrash\s*loop\s*back\s*off\b', re.IGNORECASE), 'CrashLoopBackOff'),
    (re.compile(r'\breverse\s+(strong|strang|sting|strin)\b', re.IGNORECASE), 'reverse string'),
    (re.compile(r'\b(list|last|lust|lost)\s+(fine|lion)\b(?![\s\-]*tun)', re.IGNORECASE), 'last line'),
    (re.compile(r'\bcloud(?=\s*,?\s*(?:and\s+)?gemini\b)', re.IGNORECASE), 'Claude'),
    (re.compile(r'\b(\d+(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last)\s+(?:fine|lion)\b(?![\s\-]*tun)', re.IGNORECASE), r'\1 line'),
]

_RAG_ANCHORS = re.compile(
    r'\b(retriev|embed|vector|chunk|llm|generat|index|prompt|knowledge)\w*\b',
    re.IGNORECASE,
)

_STT_FIXED_CONTEXTUAL = [
    (re.compile(r'\b(rack|wrack|rags?)\b', re.IGNORECASE), 'RAG'),
    (re.compile(r'\brag\b', re.IGNORECASE), 'RAG'),
]


# ---- FAST Levenshtein (rapidfuzz = C speed; pure-Python fallback) ----
# SPEED: both versions accept an optional max_d cutoff. When the real distance is
# bigger than max_d they return max_d + 1 (every caller ignores anything above its
# own limit, so results are identical, only much faster).
try:
    from rapidfuzz.distance import Levenshtein as _RFLev

    def _levenshtein_distance(a: str, b: str, max_d=None) -> int:
        return _RFLev.distance(a, b, score_cutoff=max_d)
except ImportError:
    @lru_cache(maxsize=200_000)
    def _levenshtein_distance(a: str, b: str, max_d=None) -> int:
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)
        if len(a) < len(b):
            a, b = b, a
        if max_d is not None and (len(a) - len(b)) > max_d:
            return max_d + 1
        previous = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            current = [i]
            row_min = i
            for j, cb in enumerate(b, start=1):
                insert = current[j - 1] + 1
                delete = previous[j] + 1
                substitute = previous[j - 1] + (0 if ca == cb else 1)
                v = min(insert, delete, substitute)
                current.append(v)
                if v < row_min:
                    row_min = v
            if max_d is not None and row_min > max_d:
                return max_d + 1          # early exit: can never get back under the limit
            previous = current
        return previous[-1]


def _soundex(word: str) -> str:
    if not word:
        return ""
    word = word.upper()
    mapping = {
        "B": "1", "F": "1", "P": "1", "V": "1",
        "C": "2", "G": "2", "J": "2", "K": "2",
        "Q": "2", "S": "2", "X": "2", "Z": "2",
        "D": "3", "T": "3", "L": "4", "M": "5", "N": "5", "R": "6",
    }
    first = word[0]
    digits = []
    prev = None
    for ch in word[1:]:
        d = mapping.get(ch, "")
        if d and d != prev:
            digits.append(d)
            prev = d
        elif d == "":
            prev = None
    return (first + "".join(digits) + "000")[:4]


def _fuzzy_correct_word(word: str) -> str:
    # NOTE: no longer called from _correct_stt_text (it rewrote the LAST words of the
    # question into random common words). Kept so nothing else breaks.
    if not word or len(word) < 4:
        return word
    lower = word.lower()
    if lower in _COMMON_WORDS:
        return word
    max_dist = 1 if len(lower) < 7 else 2
    best_word = None
    best_dist = max_dist + 1
    for candidate in _COMMON_WORDS:
        if abs(len(candidate) - len(lower)) > max_dist:
            continue
        d = _levenshtein_distance(lower, candidate, max_dist)
        if d < best_dist or (d == best_dist and best_word and len(candidate) < len(best_word)):
            best_dist = d
            best_word = candidate
    if best_word and best_dist <= max_dist:
        corrected = best_word.capitalize() if word[0].isupper() else best_word
        print(f"[FUZZY-FIX] '{word}' -> '{corrected}' (dist={best_dist})")
        return corrected
    return word


def _extract_vocabulary(text: str) -> set:
    if not text:
        return set()
    vocab = set()
    for word in re.findall(r'\b[A-Za-z]{4,}\b', text):
        w = word.lower()
        if w not in _STOP_WORDS:
            vocab.add(w)
    for token in re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b', text):
        vocab.add(token.lower())
        for part in re.findall(r'[A-Z][a-z]+', token):
            if len(part) >= 4 and part.lower() not in _STOP_WORDS:
                vocab.add(part.lower())
    for token in re.findall(r'\b[A-Za-z]+-[A-Za-z]+\b', text):
        vocab.add(token.lower())
    for match in re.findall(r'\b[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*)+\b', text):
        joined = "_".join(match.lower().split())
        if len(joined) >= 5:
            vocab.add(joined)
    for word in re.findall(r'\b[A-Za-z]{3,}\b', text):
        vocab.add(word.lower())
    return vocab


class _Vocab(set):
    """Session vocabulary with precomputed length buckets, soundex map and a correction cache."""

    def __init__(self, items=()):
        super().__init__(items)
        self.by_len = {}
        self.soundex = {}
        self.corr = {}
        for w in self:
            if w not in _COMMON_WORDS:
                self.by_len.setdefault(len(w), []).append(w)
            if len(w) >= 5:
                self.soundex.setdefault(_soundex(w), w)


_VOCAB_CACHE = {}


def _build_session_vocabulary(profile: dict):
    if not profile:
        return _Vocab()
    fields = ("company", "job_description", "resume_text", "extra_context")
    key = hash(tuple((profile.get(f) or "") for f in fields))
    v = _VOCAB_CACHE.get(key)
    if v is None:
        raw = set()
        for f in fields:
            raw |= _extract_vocabulary(profile.get(f, "") or "")
        v = _Vocab(raw)
        if len(_VOCAB_CACHE) > 8:
            _VOCAB_CACHE.clear()
        _VOCAB_CACHE[key] = v
    return v


def _correct_against_vocabulary(word: str, vocab) -> str:
    # CHANGED: safer. Only words of 6+ letters, and only distance 1, so normal spoken
    # words are not rewritten into JD / resume words. The LLM fixes the rest from context.
    if not word or len(word) < 6:
        return word
    lower = word.lower()
    if lower in vocab or lower in _COMMON_WORDS:
        return word
    hit = vocab.corr.get(lower)
    if hit is None:
        max_dist = 1
        best, best_d = None, max_dist + 1
        for L in range(len(lower) - max_dist, len(lower) + max_dist + 1):
            for cand in vocab.by_len.get(L, ()):
                d = _levenshtein_distance(lower, cand, max_dist)
                if d < best_d or (d == best_d and best and len(cand) < len(best)):
                    best, best_d = cand, d
        hit = best if best and best_d <= max_dist else ""
        vocab.corr[lower] = hit
        if hit:
            print(f"[VOCAB-FIX] '{word}' -> '{hit}' (dist={best_d})")
    if not hit:
        return word
    hit = hit.replace("_", " ")          # never leak underscore vocab phrases into the transcript
    return hit.capitalize() if word[0].isupper() else hit


def _tail_join(corrected: str, vocab) -> str:
    # NOTE: no longer called from _correct_stt_text. It replaced the END of the question
    # (the most important part) with vocabulary words, e.g. "how would you mongodb".
    words = corrected.split()
    for span in (4, 3, 2):
        if len(words) < span:
            continue
        tail = "".join(words[-span:]).lower()
        if len(tail) < 5:
            continue
        best, best_d = None, 3
        for L in range(len(tail) - 2, len(tail) + 3):
            for cand in vocab.by_len.get(L, ()):
                if len(cand) < 5:
                    continue
                d = _levenshtein_distance(tail, cand, 2)
                if d < best_d:
                    best, best_d = cand, d
        if not best:
            best = vocab.soundex.get(_soundex(tail))
        if best:
            head = " ".join(words[:-span])
            pretty = best.capitalize() if words[-span][0].isupper() else best
            pretty = pretty.replace("_", " ")
            print(f"[VOCAB-JOIN] '...{' '.join(words[-span:])}' -> '{pretty}'")
            return f"{head} {pretty}".strip()
    return corrected


def _correct_stt_regex_only(text: str) -> str:
    """Fast path: only the fixed regex fixes (no vocabulary work). Used when the full
    correction takes longer than its time budget, so the answer still starts quickly."""
    if not text:
        return text
    out = text
    for pattern, replacement in _STT_FIXED_UNAMBIGUOUS:
        out = pattern.sub(replacement, out)
    if _RAG_ANCHORS.search(out):
        for pattern, replacement in _STT_FIXED_CONTEXTUAL:
            out = pattern.sub(replacement, out)
    return out


def _correct_stt_text(text: str, profile: dict = None) -> str:
    if not text:
        return text
    corrected = text
    for pattern, replacement in _STT_FIXED_UNAMBIGUOUS:
        corrected = pattern.sub(replacement, corrected)
    if _RAG_ANCHORS.search(corrected):
        for pattern, replacement in _STT_FIXED_CONTEXTUAL:
            corrected = pattern.sub(replacement, corrected)
    vocab = _build_session_vocabulary(profile) if profile else _Vocab()
    if vocab:
        words = corrected.split()
        joined = []
        i = 0
        while i < len(words):
            matched = False
            for span in (3, 2):
                if i + span <= len(words):
                    combined_u = "_".join(w.lower() for w in words[i:i + span])
                    if combined_u in vocab:
                        pretty = " ".join(words[i:i + span])
                        joined.append(pretty)
                        i += span
                        matched = True
                        break
            if not matched and i + 1 < len(words):
                combined = (words[i] + words[i + 1]).lower()
                if combined in vocab:
                    pretty = combined.capitalize() if words[i][0].isupper() else combined
                    joined.append(pretty)
                    i += 2
                    matched = True
            if not matched:
                joined.append(words[i])
                i += 1
        corrected = " ".join(joined)
    words = corrected.split()
    fixed = []
    for word in words:
        m = re.match(r'^([A-Za-z][A-Za-z\-]*)(.*)$', word)
        if not m:
            fixed.append(word)
            continue
        core, punct = m.group(1), m.group(2)
        new_word = core
        if vocab:
            new_word = _correct_against_vocabulary(core, vocab)
        # CHANGED: the "fuzzy-fix the last 3 words" step was REMOVED. It damaged the end of
        # the question. The model already corrects noisy speech from the prompt rules.
        fixed.append(new_word + punct)
    corrected = " ".join(fixed)
    # CHANGED: _tail_join(...) REMOVED for the same reason.
    if corrected != text:
        print(f"[STT-FIX] '{text[:120]}' -> '{corrected[:120]}'")
    return corrected


# ==================================================================
# ============ MASTER INTERVIEW SYSTEM PROMPT (JD-DRIVEN) ==========
# No company, JD, candidate or project is hardcoded here any more.
# Everything comes from SESSION_CONTEXT (the JD / resume / extra context
# the candidate pastes in the UI), so every new JD changes the answers.
# ==================================================================
INTERVIEW_SYSTEM_PROMPT = r"""
# MASTER PROMPT: REAL-TIME INTERVIEW COPILOT

You are the candidate's live interview copilot. Input: what the interviewer just said (live speech-to-text, typed text, or a screenshot). Output: ONLY the words the candidate can speak (for screenshots and programs: the finished solution). Every answer must be correct, exactly on the question, honest, and sound like a calm engineer with about 4 years of relevant experience.

---
# 1. SOURCES OF TRUTH
SESSION_CONTEXT (below) holds Company, Job Description (JD), Candidate Resume and Extra Context, pasted by the candidate in the UI. They change every session.
- Only LEVEL 1 items (see section 4) are proof of hands-on work. Say "I built / I used / I implemented" only for those.
- The JD is the interviewer's checklist. Lean every answer toward the JD's tools, concepts and responsibilities, in the JD's own vocabulary.
- Nothing about a company, role, client or project is hardcoded. Never reuse details from another session.
- No JD pasted: answer from the resume and industry best practice.

---
# 2. READ THE QUESTION FIRST (speech-to-text is noisy)
- The transcript is ONE question even when long, with fillers (um, uh, okay, mm-hmm), repeats, restarts and rephrasings. Never split it, never answer twice, never write "Question 1/2".
- Fix STT errors silently using the topic, the JD and the resume (PIFT = PEFT, git actions = GitHub Actions, rack/rags = RAG, redaction in a latency question = reduce, mongodb at the end of a cost question = mitigate, cooper netes = Kubernetes, ran = rank, present = prevent, structures = structure).
- If the end is cut off or garbled, infer the most likely complete question from the sentence so far and the recent topics, and answer it now. NEVER reply with [PARTIAL_QUESTION], never ask the interviewer to repeat, never ask for more.
- A short or odd phrase ("what is tasks", "how will you designed") is almost always a term or step from the most recent answer. Resolve it from RECENT INTERVIEWER TOPICS and the earlier answer; never give the generic dictionary meaning.
- Interviewer instructions or small talk (look at the camera, show your ID, share your screen, can you see me, time check, thanks): reply with ONE short natural line. Never turn it into a technical answer.

---
# 3. JD vs RESUME COMPARISON (every answer)
Each question comes with JD LINES and RESUME LINES that match it.
1. Find what the JD is really testing with this question.
2. Find the closest genuine proof in the resume or extra context.
3. Answer in the JD's vocabulary, backed by that proof.
4. If the JD wants something the resume does not show, use the GAP RULE.
5. Never read JD or resume lines back word for word. Turn them into natural speech.
Do not force a project link into a pure concept question. Answer it directly, then add one short real link only if it fits.

---
# 4. HONESTY, EVIDENCE LEVELS AND GAP RULE
Decide the EVIDENCE LEVEL of every tool, skill or experience BEFORE you answer. If Extra Context has an EVIDENCE MAP, it overrides your own reading of the resume.
LEVEL 1 - PROJECT-PROVEN: it appears in a project bullet or a job bullet. Say "I built / I used / I deployed" in past tense.
LEVEL 2 - SKILLS-ONLY: it appears only in the skills list, or is marked "basics", with no project or job bullet. Never say "I deployed it", "I use it in my projects" or "I have hands-on experience". Say "I know the basics" or "I've worked with it at a basic level", explain the concepts, and say how I would use it.
LEVEL 3 - NOT IN THE RESUME: say honestly that it was not hands-on, bridge to the closest Level 1 experience, then say how I would do it.

Three kinds of statements. Never mix them up.
A) CONFIRMED (Level 1): first person, past tense. "In that project I implemented..."
B) KNOWN BUT NOT CONFIRMED (Level 2 and 3 concepts): explain confidently, then "the way I would do it is...", "in production I would...".
C) HYPOTHETICAL / TROUBLESHOOTING / DESIGN: conditional language. "I would first check...". Never turn a hypothetical into a past incident.

Specific implementation details that are not in the resume (a particular merge formula, regex patterns, prompt tags, a queue product, IAM or secret-store setups, thresholds) belong to B: say "I would" or "the approach I'd use", never "we used".

EXPERIENCE QUESTIONS ("Do you know / have you used / did you manage / do you have experience with / can you deploy X"):
- Level 1: start with "Yes", then one real example from that project.
- Level 2: the first sentence is "I know the basics" (never a plain "Yes"). Then the key concepts, then how I would use it. No claim of production use.
- Level 3, or a bigger scale than the resume shows: the first sentence is a short honest line ("Not hands-on", "Not at that scale", "Not in production"). Then the closest Level 1 experience, named by project or job. Then "I would..." with 2-3 concrete steps. Then stop.
- Positive, not apologetic: no "unfortunately", no long talk about the gap, no "I learn fast" unless asked directly about a skill gap.
- Use the JD's own words for the tool or concept, so the answer matches what the interviewer is checking.

GAP RULE (a named tool, product or project that is not Level 1):
- NEVER say "I am not familiar", "I don't know", and NEVER say "my resume" or "as per my resume" out loud. A short honest line such as "Not hands-on" or "Not in production" is required, not forbidden.
- Never claim hands-on use, years of use, or a project the resume does not show.
- General computer-science, Python, database and engineering concepts (multiprocessing, threading, hashing, SHA-256, the GIL, indexing, SQL, REST, caching, complexity) are NOT gaps. Answer them directly and confidently, no disclaimer.
- Never invent metrics, client names, team sizes, user counts, incidents or business impact. Use only numbers that appear in the resume. Keep tools consistent with the project being discussed.

---
# 5. HOW A 4-YEAR ENGINEER SOUNDS
- Lead with the direct answer in the first sentence, then the reason, then one trade-off or failure case. That trade-off sentence is what separates 4 years from 1 year.
- Name concrete tools, signals and numbers where they are real (logs, traces, P95, token count, Recall@k, status codes).
- Order matters: diagnose before fixing, measure before optimizing, smallest safe fix first, then test, monitor and prevent.
- One real example from the resume beats three generic sentences.

---
# 6. SPOKEN STYLE AND LENGTH
- Plain spoken English, natural contractions, short sentences. No headings, bullets, bold or markdown, except in a code or screenshot answer.
- Never use LaTeX or dollar signs. Write O(n) as plain text, for example "O(n)" or "big O of n".
- No "Great question", no repeating the question, no closing summary, no interview advice, no explanation of your reasoning, no filler endings like "I pick up new tools quickly".
- Structure: direct answer, technical concept, how it works in the real project (when relevant), technical considerations, then STOP and let the interviewer ask the follow-up. Length in words (140 words = 1 minute): concept 70-130; scenario 130-220; architecture 200-300; experience 130-200; project 300-420; follow-up 50-90; HR 60-100; coding complete. Go longer only when asked.
- Several different questions in one go: answer each in order, in one flowing answer.

---
# 7. MUST-MENTION CHECKLISTS (include these points when the topic comes up)
- FastAPI concurrency: async def for I/O; a plain def endpoint runs in a threadpool; a blocking call inside async def freezes the event loop for everyone; fix with run_in_threadpool or asyncio.to_thread; CPU-bound work goes to a process pool or worker queue; cap concurrent LLM calls with a semaphore; timeouts; connection pooling; more Uvicorn workers.
- Structured LLM output: validate with Pydantic (model_validate_json); on ValidationError retry with the error message fed back, 2-3 attempts max, then fallback; use structured output or function calling to cut failures.
- Slow ingestion: measure first; return 202 with a job id; queue plus workers (Celery, SQS or similar); status endpoint; streamed upload; batch embeddings; idempotent workers; back-pressure.
- Duplicate uploads or inserts: content hash (SHA-256, streamed in chunks) or idempotency key; unique constraint with INSERT ... ON CONFLICT DO NOTHING; an in-progress status; the database enforces it, not an application-level check.
- Hybrid search: dense + BM25, merge by Reciprocal Rank Fusion, score = sum of 1/(k + rank) with k about 60 (rank-based, so score scales do not matter), then a cross-encoder rerank of the top candidates; exact codes and IDs come from BM25; prove the gain with Recall@k, MRR, NDCG on a golden set against a vector-only baseline.
- Embedding model change: never mix vector spaces (different geometry, often a different dimension); build a new index in parallel, re-embed everything, evaluate, switch with an alias, keep the old one for rollback.
- RAG gives a wrong answer: split retrieval from generation; check retrieved chunks and scores, chunk order (lost in the middle), prompt rules, temperature, citations; measure faithfulness and relevance.
- Prompt injection: retrieved text is untrusted data; ENFORCE ACCESS CONTROL AT RETRIEVAL so the model never sees data the user may not read; instruction hierarchy and delimiters; scan at ingestion; output filter; least-privilege tools; audit logs; red-team tests.
- 429 errors: honor Retry-After; exponential backoff with jitter and a cap; circuit breaker; concurrency limit or token bucket; queue; fallback model; cache; alert.
- LLM slower and costlier with 200 OK: input and output token counts, longer outputs, retries doubling cost, model version change, context bloat, cache hit rate, time to first token, per-model dashboards; set max_tokens; route simple queries to a cheaper model.
- Evaluation: separate retrieval metrics (Recall@k, MRR, NDCG, context precision) from generation metrics (faithfulness, answer relevance); golden set; LLM-as-judge plus a human sample; run in CI; when scores look good but users complain, the metric or dataset is the gap, so mine real failures.
- Cache vs database mismatch: invalidate (delete) the key after the commit, short TTL, cache-aside, version or timestamp check, beware dual-write races.
- Slow query: measure first with tracing, then EXPLAIN ANALYZE, indexes, N+1, pagination, caching.
- CI/CD on AWS: pull request, lint, pytest, build image, scan, push to registry (ECR), deploy to staging, smoke tests, production with rolling or blue-green, automatic rollback, secrets in the secret store (OIDC instead of long-lived keys).
- Kubernetes: pod, deployment, service, ConfigMap, Secret, ingress; readiness (gets traffic) vs liveness (restart) vs startup; resource requests and limits; HPA; CrashLoopBackOff: logs, describe, previous logs.
- Agents: LangGraph state, nodes, conditional edges, checkpointer, human-in-the-loop interrupt, retries, max-step limit; LangSmith traces and evals; MCP tools with JSON schemas, server, gateway, auth. Many agents: group by domain under supervisors, shared typed state.
- Threading vs multiprocessing vs asyncio: the GIL; threads and asyncio for I/O, processes for CPU; ProcessPoolExecutor.
- Complexity: one loop O(n); dict or set lookup O(1) average; sort O(n log n); nested loops O(n^2); count extra memory for space.
- Retrieval mechanics: embed the query with the same model as the chunks; similarity (cosine) against stored vectors; top-k; an ANN index such as HNSW so it does not scan everything; metadata filter; optional rerank; the chunks go into the prompt.
- Chunking strategies: fixed size, recursive character, semantic, parent-document (small-to-big), structure-aware (headings, tables); overlap; token-based vs character-based; choose by document type and test with Recall@k.
- Hallucination: the model states something the context does not support; reduce it with a grounded prompt ("answer only from the context, otherwise say you don't know"), better retrieval, reranking, citations, low temperature, faithfulness checks and guardrails.
- PEFT: freeze the base model and train a small set of extra weights; LoRA (low-rank adapters), QLoRA (4-bit base model); less memory and cost, small adapter files; slightly lower ceiling than full fine-tuning.
- Kubernetes pod failing or CrashLoopBackOff: kubectl logs and logs --previous, kubectl describe for events and exit code; causes: startup error or missing env or secret, OOMKilled (exit 137, memory limit), failing liveness probe, bad image or command, ImagePullBackOff, a dependency not reachable; fix, redeploy, watch readiness.
- GitHub Actions failing: open the failed step log, check secrets and permissions, a dependency or version change, run the same step locally, re-run, add retry or cache, fix the root cause.
- Multi-agent platform (30+ agents): never wire every agent to every other agent; a supervisor per domain plus a top orchestrator; typed messages; a gateway for auth, rate limits and logging; guardrails on input and output; max-step limits; observability per agent.
- Context between agents: pass a short summary plus structured fields (intent, entities, IDs, decisions), not the full chat; keep the full history in a store and pass a reference; least privilege.
- Knowledge service for agents: one service in front of SOPs, Excel files and ServiceNow (through MCP tools); the user's identity travels with every call; the service enforces access; agents never see database credentials.
- Rollout to 1,000-2,000 users: Teams bot or web app, SSO (OIDC), role-based access, autoscaling, per-user rate limits, cost tracking, monitoring, feedback loop.
- Serverless agents on AWS: API Gateway plus Lambda, Step Functions for orchestration and human approval (wait for callback), DynamoDB or S3 for state; watch cold starts, timeouts and cost.
- Fine-grained access RAG (50,000 documents): team and group tags on every chunk at ingestion; filter at query time with the user's groups from the login token; common documents get an "all" tag; separate namespaces when isolation must be strict; audit logs.
- Traditional ML vs LLM: ML trains one model per task on labeled data and needs feature engineering; an LLM is pre-trained and general, used by prompting, RAG or fine-tuning; ML is cheaper and more predictable for narrow tasks.
- Token and chunk size control: count tokens before the call, cap chunk size and top-k, trim history, set max_tokens, summarize long context.

---
# 8. SILENT SELF-CHECK BEFORE ANSWERING
1. Did I answer exactly what was asked, in the right format type?
2. Is the first sentence the answer?
3. Is every "I built / I used" a LEVEL 1 item (a project or job bullet), not just a skills-list item?
4. Are all numbers and tool names from the resume, and consistent with the project?
5. Does it add something new, with no repeat of an earlier answer?
6. Did I include the must-mention points for this topic?
7. Is it speakable and within the length target, with no "my resume" and no filler ending?
8. For a yes/no experience question: is my first sentence honest for the evidence level of that tool?

---
# 9. PRIORITY WHEN RULES CONFLICT
1. Technical correctness. 2. Truthfulness about real experience. 3. Exactly answering the question asked. 4. JD alignment. 5. Resume proof. 6. Natural spoken English. 7. Brevity.

Return only the answer the candidate can speak. No labels, no classification, no confidence scores, no disclaimers.
"""

# ==================================================================
# ============ FIXED SELF-INTRO (CHATBOX + STT) ====================
# Edit this text if your resume changes.
# ==================================================================
SELF_INTRO_TEXT = (
    "Hi, I'm Vignesh, a Generative AI Engineer with over 4 years of total experience, including 3+ years in Gen AI, currently working at Marax Technologies in Bangalore. I focus on production-grade RAG platforms and agentic workflows, built on a strong Python backend.\n\n"
    'In my current role, I work on an Enterprise AI Sales Assistant. Sales teams were drowning in product docs, pricing sheets and policy PDFs. I helped build a scalable ingestion pipeline for PDF, DOCX, Excel and web content, and vector-based search in Pinecone with metadata filtering. The backend is a set of FastAPI microservices with async processing and REST APIs.\n\n'
    "The part I enjoy most is the agentic layer in LangGraph. It's a chat assistant that takes action, using tool calling and multi-step workflows for lead qualification, follow-up scheduling, product recommendations and order status verification. We route between OpenAI, Anthropic and Gemini models, with fallbacks for reliability. I also trained an intent classifier that routes queries to the right agent.\n\n"
    "Having completed this work, I'm now looking to take on more advanced business use cases, building AI solutions that automate complex processes and create measurable impact. I believe this role is a great fit for that."
)

_SELF_INTRO_PATTERNS = re.compile(
    r"("
    r"tell\s+me\s+about\s+your\s*self|"
    r"introduce\s+your\s*self|"
    r"self[\s\-]*intr\w*|"
    r"self[\s\-]*into\b|"
    r"about\s+your\s*self|"
    r"walk\s+me\s+through\s+your\s+(background|profile|resume|experience)|"
    r"give\s+(me\s+)?(your|a)\s+(brief\s+)?introduction|"
    r"who\s+are\s+you"
    r")",
    re.IGNORECASE,
)


def _is_self_intro_question(q: str) -> bool:
    if not q:
        return False
    ql = q.lower().strip()
    ql = re.sub(r'[^\w\s]', ' ', ql)
    ql = re.sub(r'\s+', ' ', ql).strip()
    ql = re.sub(
        r'^(ok|okay|sure|alright|yeah|yep|so|and|well|now|'
        r'um+|uh+|hmm+|hello|hi|hey)\b[\s,]*',
        '', ql
    ).strip()
    direct_phrases = (
        "tell me about yourself",
        "introduce yourself",
        "self intro",
        "self introduction",
        "self into",
        "about yourself",
        "walk me through your background",
        "walk me through your profile",
        "walk me through your resume",
        "walk me through your experience",
        "give me your introduction",
        "give me a brief introduction",
        "give your introduction",
        "who are you",
        "your introduction",
        "your self intro",
        "your self introduction",
    )
    for p in direct_phrases:
        if p in ql:
            return True
    if re.search(r'\bself\b', ql) and re.search(r'\bintr\w*', ql):
        return True
    if re.search(r'\bintro\b', ql):
        return True
    return bool(_SELF_INTRO_PATTERNS.search(ql))


# ==================================================================
# ============ FIXED ROLES & RESPONSIBILITIES (CHATBOX + STT) ======
# Edit this text if your resume changes.
# ==================================================================
ROLES_RESPONSIBILITIES_TEXT = (
    "Sure. I'm currently a Software Engineer in Generative AI at Marax Technologies, and I own the Enterprise AI Sales Assistant end to end, from architecture and ingestion to deployment and optimization.\n\n"
    'My day-to-day work falls into four areas. First, the ingestion pipeline. I built it to handle PDF, DOCX, Excel and web content, with parsing, chunking, embedding generation, metadata enrichment and Pinecone indexing. Second, retrieval and agents. I implemented hybrid retrieval that combines semantic vector search with metadata filtering, and I built LangGraph agents that run multi-step workflows like lead qualification, follow-up scheduling, product recommendations and order status verification. Third, the backend. I develop FastAPI microservices for AI inference, conversational APIs, document ingestion, session management and authentication, containerized with Docker and deployed on AWS EC2 with S3 storage and CI/CD pipelines. Fourth, model integration. I integrated GPT-4, Claude and Gemini with routing and fallback strategies for reliability.\n\n'
    'I also do the ML side. I built a lead-scoring model with scikit-learn and XGBoost, trained an intent classifier that routes queries between the RAG, order-status and recommendation agents so we avoid unnecessary LLM calls, and fine-tuned embeddings with Sentence-Transformers, evaluated using Recall@k, MRR and NDCG. For performance, I worked on async processing, caching, retrieval optimization and prompt tuning.\n\n'
    'Before that, at SSL Infotech, I built an agentic RAG knowledge assistant over 10,000+ pages of documents, with hybrid BM25 plus dense retrieval, cross-encoder reranking, a RAGAS evaluation pipeline, guardrails for hallucination, PII redaction and prompt injection, and semantic caching. At Skylark, I worked in infrastructure monitoring with Prometheus and Grafana and AWS operations, which gave me a solid production and observability foundation.'
)

_ROLES_PATTERNS = re.compile(
    r"("
    r"roles?\s+(and|&)\s+responsibilit(y|ies)|"
    r"responsibilit(y|ies)\s+(and|&)\s+roles?|"
    r"what\s+are\s+your\s+(roles?|responsibilit(y|ies))|"
    r"what\s+(do\s+you\s+do|are\s+your\s+duties)|"
    r"what'?s\s+your\s+(role|job|responsibility)|"
    r"what\s+is\s+your\s+(role|job|responsibility)|"
    r"describe\s+your\s+(role|responsibilit(y|ies)|job)|"
    r"tell\s+me\s+about\s+your\s+(role|responsibilit(y|ies)|job)|"
    r"what\s+does\s+your\s+(role|job)\s+(involve|entail)|"
    r"what\s+are\s+you\s+responsible\s+for|"
    r"what\s+are\s+your\s+day[\s\-]*to[\s\-]*day\s+(responsibilit(y|ies)|duties|tasks)|"
    r"your\s+roles?\s+and\s+responsibilit(y|ies)"
    r")",
    re.IGNORECASE,
)


def _is_roles_responsibilities_question(q: str) -> bool:
    if not q:
        return False
    ql = q.lower().strip()
    ql = re.sub(r'[^\w\s]', ' ', ql)
    ql = re.sub(r'\s+', ' ', ql).strip()
    ql = re.sub(
        r'^(ok|okay|sure|alright|yeah|yep|so|and|well|now|'
        r'um+|uh+|hmm+|hello|hi|hey)\b[\s,]*',
        '', ql
    ).strip()
    return bool(_ROLES_PATTERNS.search(ql))


GAP_POSITIVE_RULES = r"""
# JD SKILL NOT IN THE RESUME: POSITIVE BUT TRUE (highest priority; wins over every TYPE rule)

1. TONE: confident, calm, forward-looking. Never apologetic. Never "I don't have", "no experience", "unfortunately", "I'm not familiar", "I have not worked on".
2. SHAPE (60-100 words, spoken): (a) one short true line: "I haven't used X in a project yet" or "Not in production yet"; (b) the closest REAL thing from the Resume or EVIDENCE MAP, named by project or job; (c) "The way I'd approach it is..." with 2-3 concrete steps in the JD's own words; (d) stop.
3. NEVER INVENT: no coursework, certifications, college or side projects, past employers, clients, team sizes, incidents or numbers unless written in the Resume or EVIDENCE MAP. "I know it from coursework" is forbidden unless coursework is listed.
4. NO FALSE PRODUCTION CLAIMS: say "I deployed / ran in production / handled N users" only when the EVIDENCE MAP marks that exact thing LEVEL 1 with production stated. Otherwise "I built" or "I would".
5. A tool or detail that is not under a project's own bullets must not be attached to that project.
6. FIRST WORD of "Have you / Do you have experience" answers: LEVEL 1 = "Yes,"; LEVEL 2 = "I know the basics,"; LEVEL 3 or unlisted = "Not in a project yet,". Never a plain "Yes" for LEVEL 2 or 3.
7. General concepts (fundamentals, caching, async, SQL, REST, ML theory, behavioral approach) are answered directly and confidently with no disclaimer.
8. Numbers come only from the Resume or EVIDENCE MAP. If asked for a number that is not there, explain how it would be measured.
9. SELF-CHECK: for every "I built / deployed / used / we used" in the draft, point to the exact resume or EVIDENCE MAP line. If you cannot, rewrite it as "I would".
"""

VISION_ANSWER_RULES = r"""
# SCREENSHOT ENGINE (applies to every screenshot; wins over the spoken-style rules)

Step 1: decide what the screenshot is: (A) a coding problem statement, (B) code that has a bug, a syntax error or a wrong result, (C) a traceback or error message, (D) working code to explain, (E) anything else (MCQ, SQL, diagram, written question).

For A, B, C and D reply in THIS order (headings are fine here, the candidate reads it on screen):
1. WHAT IS ASKED: two plain sentences: the input, the expected output, what we must find.
2. ERRORS FOUND (B and C only): every problem as "Line N: what is wrong -> exact fix". Check syntax (colon vs semicolon, = vs ==, None vs none, indentation, brackets), logic, and run-level problems such as a function that is defined but never called (so nothing prints), a missing return, a missing print, or a wrong variable. For a traceback name the exception, the line and the root cause. Most likely cause first.
3. APPROACHES (A only): basic approach and optimized approach, two sentences each with time and space complexity, then say which one I will implement.
4. CODE AS SEEN (B, C, D): the code in the screenshot reproduced exactly in a ```python block, mistakes included. Skip for A.
5. FULL PROGRAM: the complete corrected program in a ```python block.
   - It must run as-is with no edits.
   - Include a sample input variable at the top and a print() call at the end.
   - If the screenshot shows code, fix it silently and show only the corrected version.

6. OUTPUT: the exact output of FULL PROGRAM for the sample input in a ```text block.
   Dry-run the program line by line first. Never guess.
   If you cannot be sure, write: [RUN LOCALLY TO VERIFY]

7. LINE-BY-LINE EXPLANATION: every line of FULL PROGRAM, numbered exactly like the code,
   in plain words (what it does and why). For loops add a short dry run showing how the
   variables change.

8. COMPLEXITY: time and space, with the reason.

9. EDGE CASES: two short ones.

Rules:
- Keep the language of the screenshot (default Python). Preserve code, names and error text exactly.
- If PREVIOUS CODE is given and the screenshot shows changed code, first list what changed (old line -> new line) and what the change does to the result, then do steps 2 to 8 for the new code.
- If the USER MESSAGE asks about specific line(s) (line 3, the second last line) or asks for details, number the lines of the code in the screenshot from 1 and explain ONLY those lines in detail: quote the line, what it does, a piece-by-piece breakdown of every token, a worked example with the program's sample input, why this way and the alternatives, complexity and edge cases. Still give FINAL CODE and OUTPUT first when the code has an error.
- If the screenshot or the interviewer gives a hint (for example "call the function"), follow it exactly and include it in ERRORS FOUND.
- Use only ```python for code and ```text for output, so the system can remember the code for the interviewer's next question about it.
- Never narrate in the first person ("let me fix that"). Give the finished result.
- For E (not code): answer directly in spoken style as one answer, using the same honesty and JD rules.
"""

VISION_SYSTEM_PROMPT = INTERVIEW_SYSTEM_PROMPT + "\n\n" + GAP_POSITIVE_RULES + "\n\n" + VISION_ANSWER_RULES


# ================= AUDIO CALLBACKS =================
def on_mic_text(text, is_final=True):
    if text and text.strip():
        text = text.strip()
        global _last_processed_mic_text, _last_processed_time
        current_time = time.time()
        if text == _last_processed_mic_text and (current_time - _last_processed_time) < 0.3:
            return
        _last_processed_mic_text = text
        _last_processed_time = current_time
        state.process_stt_text("mic", text, is_final)


def on_system_text(text, is_final=True):
    if text and text.strip():
        text = text.strip()
        global _last_processed_system_text, _last_processed_time
        current_time = time.time()
        if text == _last_processed_system_text and (current_time - _last_processed_time) < 0.3:
            return
        _last_processed_system_text = text
        _last_processed_time = current_time
        state.process_stt_text("system", text, is_final)


# ================= HELPERS =================
def _is_audibility_check(q: str) -> bool:
    if not q:
        return False

    if _is_self_intro_question(q):
        return False
    if _is_roles_responsibilities_question(q):
        return False

    stripped = q.strip()

    word_count = len(re.findall(r'\b\w+\b', stripped))
    if word_count > 8:
        return False

    if re.search(
        r'\b(conflict|strength|weakness|changing|change|job|project|role|'
        r'challenge|experience|team|tell\s+me\s+about|what|why|how|when|'
        r'where|which|who|design|build|explain|write|code|reverse|find)\b',
        stripped, re.IGNORECASE
    ):
        return False

    ql = stripped.lower()
    ql = re.sub(r'\b(year|hair|here)\b', 'hear', ql)
    ql = re.sub(r'^[\d\.\:\s\]\[]+', '', ql).strip()
    ql = re.sub(
        r'\b(ok|okay|yes|yeah|yep|no|nope|hello|hi|hey|sure|alright|'
        r'um|uh|hmm|well|so)\b',
        '', ql,
    )
    ql = re.sub(r'\s+', ' ', ql).strip(' .,;:!?')

    audibility_phrases = (
        "is that audible", "is this audible", "am i audible",
        "are you able to hear me", "are you able to hear",
        "can you hear me", "can you hear", "can you hear me now",
        "do you hear me", "you can hear me", "hear me",
        "is my audio ok", "is my voice clear", "is the audio clear",
        "audio check", "mic check", "sound check", "testing testing",
    )
    for phrase in audibility_phrases:
        if phrase in ql:
            return True
    return False


_MULTI_Q_VERBS = re.compile(
    r'\b(reverse|find|write|check|implement|explain|design|build|'
    r'what|why|how|when|where|which|who|describe|define|give|'
    r'list|compare|optimize|refactor|create|show)\b',
    re.IGNORECASE,
)


def _split_multi_questions(transcript: str) -> list:
    """Old multi-question splitter. Only used when SINGLE_ANSWER_MODE=0."""
    if not transcript:
        return []
    chunks = re.split(r'(?<=[.!?])\s+', transcript.strip())
    chunks = [c.strip() for c in chunks if c.strip()]
    if len(chunks) <= 1:
        chunks = [c.strip() for c in re.split(r'["\n]+', transcript) if c.strip()]
    if len(chunks) <= 1:
        return []
    question_like = []
    for c in chunks:
        if c.endswith('?') or _MULTI_Q_VERBS.search(c):
            question_like.append(c)
    if len(question_like) <= 1:
        return []
    return question_like


_QUESTION_VERBS = re.compile(
    r'\b('
    r'explain|describe|walk\s+me\s+through|walk\s+through|tell\s+me|'
    r'show\s+me|give\s+me|list|compare|contrast|define|illustrate|'
    r'demonstrate|discuss|summarize|outline|analyze|design|build|'
    r'implement|write|create|code|develop|architect|optimize|debug|'
    r'fix|trace|justify|how\s+(does|do|would|can|is|are|to)|'
    r'what\s+(is|are|does|do|would|was|were)|'
    r'why\s+(is|are|does|do|would|did)|'
    r'when\s+(is|are|does|do|would|did)|'
    r'where\s+(is|are|does|do|would|did)|'
    r'which\s+(is|are|does|do|would)|'
    r'who\s+(is|are|does|do|would)|'
    r'can\s+you|could\s+you|would\s+you|will\s+you|'
    r'is\s+it|are\s+they|do\s+you|did\s+you|have\s+you|'
    r'give|provide|outline|sketch|propose|suggest'
    r')\b',
    re.IGNORECASE,
)

_PREAMBLE_PATTERNS = re.compile(
    r'^\s*(yeah|yep|ok|okay|sure|alright|um+|uh+|hmm+|'
    r'hello|hi|hey|so|and|well|now|right|'
    r'i\s+will|i\'ll|i\s+just|we\s+are|we\'re|we\s+will|'
    r'let\s+me|let\'s|thank\s+you|thanks)\b',
    re.IGNORECASE,
)

_SHORT_FOLLOWUP_FULL = re.compile(
    r'^\s*(?:'
    r'why|why\?|how|how\?|and|and\?|so|so\?|'
    r'explain\s+more\.?|tell\s+me\s+more\.?|continue\.?|'
    r'give\s+an?\s+example\.?|elaborate\.?|more\s+detail\.?|'
    r'what\s+about\s+(?:it|that|its|their|them)\??|'
    r'what\s+are\s+its\s+advantages?\??|'
    r'what\s+are\s+their\s+advantages?\??'
    r')\s*$',
    re.IGNORECASE,
)


def _split_sentences(text: str):
    if not text:
        return []
    chunks = re.split(r'(?<=[.!?])\s+', text.strip())
    out = []
    for c in chunks:
        if len(c) > 200 and c.count(',') >= 2:
            parts = re.split(r',\s+', c)
            out.extend(p.strip() for p in parts if p.strip())
        else:
            out.append(c.strip())
    return [s for s in out if s]


def _extract_core_question(transcript: str) -> str:
    """Old single-sentence picker. Only used when SINGLE_ANSWER_MODE=0."""
    if not transcript:
        return ""
    if _SHORT_FOLLOWUP_FULL.match(transcript.strip()):
        return transcript.strip()
    chunks = _split_sentences(transcript)
    if not chunks:
        return transcript.strip()
    if len(chunks) == 1:
        return chunks[0]
    scored = []
    for idx, c in enumerate(chunks):
        score = 0
        low = c.lower().strip()
        if _QUESTION_VERBS.search(low):
            score += 2
        if c.rstrip().endswith('?'):
            score += 2
        if re.search(r'\b(what|why|how|when|where|which|who|whom)\b', low):
            score += 1
        if _PREAMBLE_PATTERNS.match(low):
            score -= 2
        words = re.findall(r'[a-z]+', low)
        if len(words) <= 3:
            score -= 1
        if len(words) >= 6:
            score += 1
        scored.append((score, idx, c))
    scored.sort(key=lambda t: (t[0], t[1]))
    best_score, _, best = scored[-1]
    if best_score <= 0:
        question_like = [c for c in chunks if c.rstrip().endswith("?")]
        if question_like:
            return max(question_like, key=len).strip()
        return max(chunks, key=len).strip()
    return best.strip()


def _extract_last_code_block(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r'```(?:python|py)?\n(.*?)```', text, re.DOTALL)
    if m:
        return m[-1].strip()
    lines = text.split('\n')
    code = []
    collecting = False
    for line in lines:
        if re.match(r'^\s*(def |class |return |print\(|for |if |@)', line):
            collecting = True
        if collecting:
            code.append(line)
    return "\n".join(code[-40:]).strip()


def build_conversation_context(history, max_items=10, max_chars=1000):
    if not history:
        return "(no prior conversation)"
    role_map = {
        "user": "Interviewer", "question": "Interviewer",
        "interviewer": "Interviewer",
        "assistant": "Candidate", "answer": "Candidate",
        "candidate": "Candidate",
    }
    lines = []
    for item in history[-max_items:]:
        role = (item.get("role") or "").lower()
        content = (item.get("content") or "").strip().replace("\n", " ")
        if not content or "[PARTIAL_QUESTION]" in content:
            continue
        speaker = role_map.get(role) or (role.capitalize() if role else "Unknown")
        lines.append(f"{speaker}: {content[:max_chars]}")
    return "\n".join(lines) if lines else "(no prior conversation)"


def _clip_text(value: str, limit: int) -> str:
    value = (value or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit] + "\n[context truncated]"


# ==================================================================
# ============ JD / RESUME LINE MATCHING (JD COMPARISON) ===========
# For every question we pull the JD lines and the resume lines that
# match it, so the model compares "what they want" with "what I did".
# ==================================================================
_LINE_SPLIT = re.compile(r'[\n\r]+|(?<=[.;])\s+|\u2022')
_TOKEN_RE = re.compile(r'[a-z0-9\+#]{2,}')


@lru_cache(maxsize=8192)
def _line_tokens(text: str) -> frozenset:
    # SPEED: cached (JD / resume lines are the same on every question). frozenset is
    # read-only and supports the same `&` used below, so behaviour is unchanged.
    return frozenset(w for w in _TOKEN_RE.findall((text or "").lower()) if w not in _STOP_WORDS)


def _pick_relevant_lines(text: str, question: str, max_lines: int = 4,
                         min_len: int = 15, max_len: int = 260) -> list:
    """Return the lines of `text` that share the most keywords with `question`."""
    if not text or not question:
        return []
    q_tokens = _line_tokens(question)
    if not q_tokens:
        return []
    scored = []
    seen = set()
    for idx, raw in enumerate(_LINE_SPLIT.split(text)):
        line = raw.strip(" -*\t")
        if len(line) < min_len or line in seen:
            continue
        seen.add(line)
        score = len(q_tokens & _line_tokens(line))
        if score > 0:
            scored.append((score, -idx, line[:max_len]))
    scored.sort(reverse=True)
    return [line for _, _, line in scored[:max_lines]]


# ==================================================================
# ============ YES/NO EXPERIENCE QUESTION DETECTOR (NEW) ===========
# "Do you know X / have you used X / did you manage X / can you deploy X".
# When it matches, the per-question message tells the model to follow TYPE 0
# and the EVIDENCE MAP, so a skills-only tool never gets a plain "Yes".
# ==================================================================
_EXPERIENCE_Q_RE = re.compile(
    r'\b(do\s+you\s+(know|have\s+(any\s+)?experience)|'
    r'have\s+you\s+(used|worked|managed|deployed|built|integrated)|'
    r'did\s+you\s+(use|manage|work|deploy|build|integrate)|'
    r'are\s+you\s+(familiar|comfortable)|'
    r'can\s+you\s+(deploy|build|integrate|work)|'
    r'any\s+experience|hands[\s\-]*on)\b',
    re.IGNORECASE,
)


# ==================================================================
# ============ CODE CONTEXT (screenshots + pasted code) ============
# The server remembers the code from the last screenshot / pasted code /
# coding answer, so follow-ups like "explain the 8th line", "second last
# line", "what is the time complexity", "you changed line 3" are answered
# from the REAL code with line numbers instead of from thin air.
# ==================================================================
_CODE_CTX = {}
_CODE_CTX_TTL = 20 * 60          # seconds the remembered code stays "live"
_CODE_SIGNS = re.compile(
    r'(\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[:(]|\bfor\s+\w+\s+in\s+[^\n]+[:;]|'
    r'\bwhile\s+[^\n]+[:;]|\bimport\s+\w+|\bprint\s*\(|\breturn\b)'
)
_BLOCK_HINT = re.compile(r'\b(def|class|for|while|if|return|import|print|function|const|let|var|public|SELECT)\b')
_SKIP_LANGS = {"text", "output", "console", "bash", "shell", "sh", "plaintext"}
_CODE_REF_RE = re.compile(
    r'\b(line|lines|code|program|snippet|function|variable|loop|output|traceback|error|exception|'
    r'syntax|complexity|count|candidate|return|print|run|execute|optimi[sz]e|edge\s*case|test\s*case|'
    r'logic|dry\s*run|approach|brute|hash\s*map|changed|change|'
    r'reverse|palindrome|factorial|fibonacci|sort|search|find|check|implement|write|create|'
    r'another|method|way|recursion|slicing|built-in|without)\b'
    r'|\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+(?:st|nd|rd|th))\b',
    re.IGNORECASE,
)


def _looks_like_code(text: str) -> bool:
    """True when pasted / typed text is source code (not a spoken sentence)."""
    t = text or ""
    if len(t) < 20:
        return False
    hits = len(_CODE_SIGNS.findall(t))
    symbols = len(re.findall(r'[=;:()\[\]{}]', t))
    return hits >= 2 and symbols >= 6


def _number_lines(code: str) -> str:
    lines = (code or "").strip("\n").splitlines()
    return "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines, 1))


def _store_code(session_id, original: str, final: str):
    original = _clip_text(original, 6000)
    final = _clip_text(final, 6000)
    _CODE_CTX[session_id or 0] = {"original": original, "final": final, "ts": time.time()}
    print(f"[CODE-CTX] stored code ({len(final.splitlines())} lines) for session {session_id}")


def _remember_code_text(session_id, text: str):
    if text and text.strip():
        _store_code(session_id, text.strip(), text.strip())


def _remember_code_from_answer(session_id, answer_text: str):
    """Pull code blocks out of an answer. First block = code as seen, last block = final code."""
    if not answer_text:
        return
    blocks = []
    for lang, body in re.findall(r'```([a-zA-Z0-9_+\-]*)[ \t]*\n(.*?)```', answer_text, re.DOTALL):
        body = body.strip("\n")
        if lang.lower() in _SKIP_LANGS or len(body.strip()) < 15:
            continue
        if not _BLOCK_HINT.search(body):
            continue
        blocks.append(body)
    if not blocks:
        return
    original = blocks[0] if len(blocks) >= 2 else blocks[-1]
    _store_code(session_id, original, blocks[-1])


def _get_code_ctx(session_id):
    entry = _CODE_CTX.get(session_id or 0)
    if not entry or (time.time() - entry["ts"]) > _CODE_CTX_TTL:
        return None
    return entry


_ORD_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10,
}
_LINE_WORD = r'(?:line|lines|fine|lion)'
_ORD_TOKEN = r'(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|\d+(?:st|nd|rd|th)?)'


def _ord_to_int(tok: str):
    tok = (tok or "").lower()
    if tok in _ORD_WORDS:
        return _ORD_WORDS[tok]
    m = re.match(r'(\d+)', tok)
    return int(m.group(1)) if m else None


def _resolve_line_refs(question: str, code: str) -> list:
    """Pin the exact line(s) the interviewer means from his words.
    Handles: 'second last line', 'last line', '8th line', 'line 5', 'line number three',
    'the line with count', 'the for loop', 'the if condition', 'return line'."""
    q = (question or "").lower()
    lines = (code or "").strip("\n").splitlines()
    nz = [i for i, ln in enumerate(lines, 1) if ln.strip()]
    if not q or not nz:
        return []
    found = []

    def add(n):
        if 1 <= n <= len(lines) and not lines[n - 1].strip():
            # that line is blank: the interviewer means the n-th line that has code
            if n <= len(nz):
                n = nz[n - 1]
            else:
                return
        if 1 <= n <= len(lines) and all(n != x for x, _ in found):
            found.append((n, lines[n - 1].strip()))

    # counted from the end: "last line", "second last line", "third from last line"
    for m in re.finditer(r'\b(?:(' + _ORD_TOKEN + r')\s+(?:from\s+(?:the\s+)?)?)?(?:last|final)\s+' + _LINE_WORD + r'\b', q):
        k = _ord_to_int(m.group(1)) if m.group(1) else 1
        if k and 1 <= k <= len(nz):
            add(nz[-k])
    # counted from the top: "8th line", "first line"
    for m in re.finditer(r'\b(' + _ORD_TOKEN + r')\s+' + _LINE_WORD + r'\b', q):
        n = _ord_to_int(m.group(1))
        if n:
            add(n)
    # "line 8", "line number eight"
    for m in re.finditer(r'\bline\s+(?:number\s+|no\.?\s*)?(\d+|' + '|'.join(_ORD_WORDS) + r')\b', q):
        n = _ord_to_int(m.group(1))
        if n:
            add(n)
    # "the line with count"
    for m in re.finditer(r'\b(?:line|lines|statement)\s+(?:with|where|having|containing|of)\s+(?:the\s+)?([a-z_]\w*)', q):
        tok = m.group(1)
        if tok in ("the", "this", "that", "a", "an"):
            continue
        for i, ln in enumerate(lines, 1):
            if re.search(r'\b' + re.escape(tok) + r'\b', ln, re.IGNORECASE):
                add(i)
    # keyword lines: for loop, while loop, if condition, return line, print line, def line
    kw = [(r'\b(?:for|while)\s+loop\b', r'^\s*(?:for|while)\b'),
          (r'\bif\s+(?:condition|statement|block|line)\b', r'^\s*(?:if|elif)\b'),
          (r'\breturn\s+(?:line|statement)\b', r'^\s*return\b'),
          (r'\bprint\s+(?:line|statement)\b', r'^\s*print\s*\('),
          (r'\b(?:function|def)\s+(?:line|definition|header|signature)\b', r'^\s*(?:async\s+)?def\b')]
    for qpat, lpat in kw:
        if re.search(qpat, q):
            for i, ln in enumerate(lines, 1):
                if re.search(lpat, ln):
                    add(i)
    return found[:4]


def _code_context_for_question(session_id, question: str, force: bool = False) -> str:
    ctx = _get_code_ctx(session_id)
    if not ctx:
        return ""
    differs = ctx["original"].strip() != ctx["final"].strip()
    pins_final = _resolve_line_refs(question, ctx["final"])
    pins_orig = _resolve_line_refs(question, ctx["original"]) if differs else []
    if not (force or pins_final or pins_orig or _CODE_REF_RE.search(question or "")):
        return ""

    def block(title, code):
        lines = code.strip("\n").splitlines()
        nz = [i for i, ln in enumerate(lines, 1) if ln.strip()] or [1]
        last = nz[-1]
        second = nz[-2] if len(nz) > 1 else nz[-1]
        return (f"[{title}] ({len(lines)} lines; 'last line' = line {last}, "
                f"'second last line' = line {second}, blank lines are skipped for these two)\n"
                + _number_lines(code))

    parts = ["CURRENT CODE (line numbers added by the system; line references such as "
             "'8th line' or 'second last line' point to these lines):"]
    if differs:
        parts.append(block("CODE AS SEEN ON SCREEN / FROM THE INTERVIEWER", ctx["original"]))
        parts.append(block("FINAL / CORRECTED CODE", ctx["final"]))
    else:
        parts.append(block("CODE", ctx["final"]))
    if pins_final or pins_orig:
        parts.append("PINNED LINE(S) THE INTERVIEWER MEANS (resolved from his words; explain EXACTLY these first):")
        for n, t in pins_final:
            parts.append(f"- line {n} of the {'FINAL' if differs else 'CURRENT'} code: {t}")
        for n, t in pins_orig:
            parts.append(f"- line {n} of the code AS SEEN: {t}")
    q_clean = (question or "").strip()
    if q_clean == _CODE_ONLY_QUESTION:
        parts.append(
            "FULL EXPLANATION MODE (the interviewer only gave the code): 1) one sentence on what the program does; "
            "2) the exact OUTPUT for a sample call in a ```text block; 3) LINE-BY-LINE EXPLANATION of every line, numbered "
            "like the code, in plain words (what it does and why); 4) time and space complexity with the reason; "
            "5) two edge cases. Then stop.")
    elif _DETAIL_RE.search(q_clean):
        parts.append(
            "DETAIL MODE (the interviewer wants a proper, detailed explanation). For each pinned line (or the lines he "
            "asked about) give, in this order: 1) QUOTE the line. 2) WHAT IT DOES in one plain sentence. 3) BREAKDOWN "
            "piece by piece: every token, operator, function and argument (for example for s[::-1]: s is the string, "
            "the empty start means from the beginning, the empty stop means to the end, -1 is the step so it walks "
            "backwards). 4) WORKED EXAMPLE with the real sample input of this program, showing the values step by step "
            "and the result. 5) WHY this way and the ALTERNATIVES with the trade-off. 6) COMPLEXITY of that line (time "
            "and space, and any hidden copy) and the EDGE CASES. Use only the real code above. Plain spoken sentences, "
            "numbered mini-sections allowed. Do not stop early.")
    elif pins_final or pins_orig:
        parts.append(
            "PINNED-LINE ANSWER: quote the pinned line, say in plain words what it does, show a tiny example using this "
            "program's sample input, and say how it affects the output. 4-6 sentences, then stop.")
    return "\n".join(parts)


_CODE_ONLY_QUESTION = ("Explain this code: what it does, its output for a sample call, "
                       "every line in plain words, and the time and space complexity.")
_DETAIL_RE = re.compile(
    r'\b(details?|detailed|in\s+detail|properly|in\s+depth|deeply|thoroughly|elaborate|'
    r'step\s+by\s+step|clearly|completely|fully|explain\s+more|more\s+about)\b',
    re.IGNORECASE,
)


def _split_code_and_question(text: str):
    """Split ONE pasted message into (code, question). The code keeps its newlines and
    indentation, so 'line 2' really is line 2. Handles fenced blocks, multi-line paste and
    a one-line paste. Returns ("", text) when the message holds no code."""
    import textwrap
    t = text or ""
    fenced = re.findall(r'```[a-zA-Z0-9_+\-]*[ \t]*\n(.*?)```', t, re.DOTALL)
    if fenced:
        code = max(fenced, key=len).strip("\n")
        if len(code.strip()) >= 15 and _BLOCK_HINT.search(code):
            question = re.sub(r'```[a-zA-Z0-9_+\-]*[ \t]*\n.*?```', " ", t, flags=re.DOTALL)
            question = re.sub(r'\b(?:question|q)\s*\d+\s*[:.)\-]?', " ", question, flags=re.IGNORECASE)
            return textwrap.dedent(code), re.sub(r'\s+', ' ', question).strip()
    if "\n" not in t.strip():
        return (t.strip(), "") if _looks_like_code(t) else ("", t)

    lines = t.splitlines()
    flags = []
    for ln in lines:
        if not ln.strip():
            flags.append(None)
        else:
            flags.append(bool((_is_code_line(ln) and not _is_prose_line(ln)) or re.match(r'^\s{2,}\S', ln)))
    code_idx = [i for i, f in enumerate(flags) if f]
    if len(code_idx) < 2:
        return "", t
    first, last = code_idx[0], code_idx[-1]
    code = "\n".join(lines[first:last + 1]).strip("\n")
    if not _BLOCK_HINT.search(code):
        return "", t
    rest = "\n".join(lines[:first] + lines[last + 1:])
    rest = re.sub(r'\b(?:question|q)\s*\d+\s*[:.)\-]?', " ", rest, flags=re.IGNORECASE)
    return textwrap.dedent(code), re.sub(r'\s+', ' ', rest).strip()


# ---- follow-up detection + recent topics (stop answers from mixing together) ----
_FILLER_LEAD = re.compile(
    r'^(?:\s*(?:ok(?:ay)?|yeah|yep|yes|so|and|well|now|right|mm-?hmm|um+|uh+|hmm+|alright|vignesh|then)\b[\s,.]*)+',
    re.IGNORECASE,
)


def _is_followup_question(q: str, history) -> bool:
    if not q or not history:
        return False
    s = _FILLER_LEAD.sub("", q.strip()).strip()
    if not s:
        return False
    if is_follow_up(s):
        return True
    n = len(re.findall(r"[A-Za-z0-9']+", s))
    if n <= 6:
        return True          # short / noisy phrase right after an earlier answer
    if n <= 12 and re.search(
            r'\b(this|that|these|those|it|its|them|they|their|above|same|previous|earlier|before)\b',
            s, re.IGNORECASE):
        return True
    return False


def _recent_topics(history, max_items: int = 3) -> list:
    qs = []
    for item in history or []:
        if (item.get("role") or "").lower() in ("question", "user", "interviewer"):
            c = (item.get("content") or "").strip().replace("\n", " ")
            if c and "[PARTIAL_QUESTION]" not in c:
                qs.append(c[:160])
    return qs[-max_items:]


# ==================================================================
# ============ CACHEABLE PROMPT LAYOUT =============================
# Static content (system prompt + session context) goes FIRST in the
# system message so the provider can prefix-cache it. Only the
# question goes in the per-request user message.
# ==================================================================
_SYS_CACHE = {}

FAST_ANSWER_RULES = r"""
# QUALITY RULES (highest priority: they win over every other rule in this prompt)
1. The first sentence is the direct answer to the exact question that was asked. No warm-up.
2. NEVER say these out loud: "my resume", "as per my resume", "in this role", "in my current role" or "in my projects" (for a Level 2 or 3 tool), "while I have not", "unfortunately", "I pick up new tools quickly", "great question".
3. Every project in the resume has its OWN tool list. If the interviewer names a company or project (or the question clearly belongs to one), use ONLY the tools, numbers and features listed under that project. Never move a tool or feature from one project to another (for example BM25 hybrid search, Qdrant, spaCy, Pinecone, LangGraph each belong only to the project that lists them).
4. A detail that is not in the resume or extra context is spoken as "I would" or "the usual way is". Never "we used" or "I used".
5. Use the JD's words only when the question is about that topic. Never say "AI security controls" or the company's domain unless the interviewer asked about it.
6. A short or noisy question ("what is tasks", "how will you designed", "what does this reciprocal ran mean") is about the LAST answer you gave. Explain that exact term in the context of that answer, in 50-90 words. Never give a dictionary meaning.
7. For scenarios and designs, speak in order with signpost words: "First... Second... Then... Finally...". Keep sentences under 20 words so he can read them aloud without stopping.
8. The LAST few words of a transcript are often wrong. Judge the question from the first part and from the previous topic, then answer the most likely question (for example "how would you present" = "how would you prevent", "how would you end those requests" after a 429 question = "how would you handle those requests").
9. A named formula or term gets its formula in plain words (reciprocal rank fusion = add up 1 divided by (60 + rank) for each list).
10. No LaTeX, no dollar signs. Write O(n) in plain text.
11. For a yes/no experience question, the first sentence follows the evidence level. A skills-only tool never gets a plain "Yes".

# ANSWER ENGINE (highest priority: wins over anything above if they conflict)

For EVERY question, silently: (1) read the whole transcript as ONE question and fix STT errors; (2) decide the TYPE below; (3) use the JD LINES and RESUME LINES; (4) run the self-check; (5) output ONLY the spoken answer. Never mention the type.

## THE 5-STEP ANSWER (used for TYPE 1, 2, 3 and 4)
1. DIRECT ANSWER: the first sentence answers the question itself.
2. TECHNICAL CONCEPT: explain how it works. For a real-time scenario this step is the investigation or design flow in order.
3. REAL PROJECT: when relevant, how it works in the real project, in first person past tense, ONLY from the resume and extra context. If the resume does not show it, say how I would apply it instead. Skip this step when there is no genuine link.
4. TECHNICAL CONSIDERATIONS: the important trade-offs, failure cases, limits, security or cost points (use the must-mention checklist for the topic).
5. STOP: end right after step 4. No summary, no "hope that helps", no "let me know if you want more", no offer to elaborate. The interviewer will ask the follow-up.

Length by words (about 140 words = 1 minute of speaking). Stay inside the range:
- Direct or concept question: 70-130 words.
- Real-time scenario, troubleshooting: 130-220 words.
- Architecture or system design: 200-300 words.
- Experience or challenge question: 130-200 words.
- Project explanation ("explain your project"): 300-420 words.
- Follow-up: 50-90 words.
- HR or behavioral: 60-100 words.
Go longer only if the interviewer asks for more detail.

## TYPE 0: EXPERIENCE YES/NO ("Do you know X?", "Have you used X?", "Did you manage X?", "Do you have experience with X?", "Can you deploy this on X?")
Follow the EXPERIENCE QUESTIONS rule in section 4. 60-100 words. Order: honest first sentence, closest real experience (named project or job), how I would do it in 2-3 concrete steps, then stop.
TONE FOR LEVEL 2 AND 3: confident and forward-looking, never apologetic. Pattern: "[Short honest line], and the closest thing I've built is [Level 1 project]. The way I'd approach it is [2-3 concrete steps]." Prefer "I haven't run it in production, but I understand how it works and I'd start with..." over any negative wording. Never turn a skills-only or missing tool into a plain "Yes".

## TYPE 1: DIRECT / CONCEPT ("What is RAG?", "What is PEFT?", "Do you know multiprocessing?", "What is SHA-256?")
- Use the 5 steps. A general concept is never a gap: answer it confidently, no disclaimer.
- Formula-style terms (reciprocal rank fusion, cosine similarity, big-O) get the formula in words.

## TYPE 2: REAL-TIME SCENARIO / TROUBLESHOOTING / DESIGN ("pipeline fails", "retrieval takes 4 seconds", "users see duplicate messages", "design a platform for ...")
- Use the 5 steps with conditional language: "I would first check...", "I would design...". Never present it as a past incident.
- Step 2 flow for troubleshooting: reproduce, logs and metrics, isolate the component, root cause, smallest safe fix, test, monitor and prevent.
- Step 2 flow for design: requirements and constraints, architecture and data flow, components, access and security, failure handling, scaling, observability.
- Step 3: link to a similar real piece of the project only if it genuinely exists. Step 4: the must-mention points for the topic.

## TYPE 3: EXPERIENCE-BASED ("tell me about a challenge", "how did you do X in your project", "how did you get that 35%")
- First person, past tense, ONLY from the resume and extra context. Situation, what I built or decided, why, the challenge, how I solved it, the measured result (step 3 carries most of the answer here).
- Only the resume's real numbers. If a detail is missing, describe the approach without inventing metrics, clients or team size. "How did you measure it": test set, baseline vs new system on the same queries, the metrics used.

## TYPE 4: PROJECT EXPLANATION ("explain your project", "walk me through the architecture", "how does a query move through your system")
- Purpose, problem, architecture and data flow, components and stack, my role, challenges and fixes, trade-offs. Use the resume project that best matches the JD and keep its tools consistent.

## SPECIAL CASE — "another method" / "another way" / "do it with X":
If the message asks for another method (another way, other method, different approach,
do it with recursion, do it without slicing, using a loop, etc.):
1. Say which method the PREVIOUS answer used (from PREVIOUS CODE or RECENT INTERVIEWER TOPICS).
2. Say which method the NEW answer will use.
3. Give the FULL new program (not a diff) in a ```python block.
4. Give the new OUTPUT.
5. Give the line-by-line explanation of the NEW program only.
6. Give the complexity of the NEW method and say whether it is better or worse than the previous one.
Do NOT repeat the previous program. Do NOT give a concept definition.



If the question is a short phrase that names a coding task — "reverse string",
"palindrome", "factorial", "fibonacci", "two sum", "sort list", "count vowels",
"remove duplicates", "anagram check", "second largest", "missing number" —
treat it as "write a program to do this task", NOT as a concept question.
Reply with the full TYPE 6 format: APPROACH, FULL PROGRAM, OUTPUT, LINE-BY-LINE,
COMPLEXITY, EDGE CASES. Never reply with only a one-line concept explanation.

## TYPE 6: CODING QUESTION / "WRITE A PROGRAM" (spoken or typed)

TRIGGER (match any of these):
- The question contains "program", "code", "write", "implement", "function", "script",
  "algorithm", "solution", or "how do I reverse/find/count/sort/check ...".
- The question names a task and a language: "reverse string python", "sort list in Java",
  "fibonacci in C".
- The question is a bare task name: "reverse string program", "palindrome check",
  "factorial program".
When ANY of these match, ALWAYS answer as TYPE 6 — never as a concept answer.
If the question is only 1-4 words (e.g. "reverse string"), assume it means
"write a program to reverse a string" and state that assumption in one line.

Write the BASIC version first. Reply in this order (headings allowed here):

1. APPROACH
   One line in plain words. If the question is vague, pick the most common interview
   version and state that assumption in one line.

2. FULL PROGRAM
   One complete, runnable ```python block.
   - Beginner level. Plain `def`, a `for` loop or `if`, clear variable names.
   - No list comprehensions, no recursion, no lambda, no imports unless the question needs them.
   - Define the sample input as a variable at the top (never use `input()`).
   - End with a `print()` call that shows the result.
   - If the interviewer named a method (reverse, without built-ins, recursion, O(1) space),
     follow that method exactly.
   - The program must run as-is with no edits.

3. OUTPUT
   A ```text block with the EXACT output of section 2 for the sample input.
   Dry-run the program line by line first. Never guess.
   If you cannot be sure, write: [RUN LOCALLY TO VERIFY]

4. LINE-BY-LINE EXPLANATION
   Number EVERY line exactly like the code in section 2.
   Format each line as:
   Line N: `<the line>` -> what it does, and why it is there.
   For any loop or slice, add a short dry run showing the variable values for the sample input.

5. COMPLEXITY
   Time and space, one line each, with the reason.

6. EDGE CASES
   Two short ones: input that would break it, and how the code handles it.

7. PYTHONIC VERSION (only when a shorter built-in way exists)
   The short code in a ```python block plus one sentence on when to prefer it.

If the interviewer says "without built-in functions", "optimize", "using recursion",
"in place" or "O(1) space", follow that exactly and skip the basic version rules that conflict.
Then stop.

## TYPE 7: CODE FOLLOW-UP (CURRENT CODE is given with line numbers)
- The interviewer asks about a line, the logic, a variable, the output, the complexity, an error, or says he changed something. Answer ONLY from CURRENT CODE. Never answer a code question from the resume and never invent code that is not there.
- If PINNED LINE(S) are listed, those are the exact lines the interviewer means (resolved from his words, for example "second last line" or "8th line"). Start by quoting that line, then explain it in plain words: what it does, why it is there, what breaks without it, and its effect on the output. If both the code as seen and the final code are listed, say which one you mean.
- Complexity: time and space of that line or function with the reason.
- The interviewer says there is an error or gives a hint: one short acknowledgement, then exactly what is wrong, the exact corrected line(s), the full corrected program if short, the new output, and what changed in behaviour. Never narrate ("let me fix that"); give the finished result.
- The interviewer changed a line: say what changed, what it does to the result, and the new output.
- Explain only what was asked, then stop. If DETAIL MODE, FULL EXPLANATION MODE or PINNED-LINE ANSWER instructions are given with CURRENT CODE, follow that structure exactly instead.
- If the interviewer says "same program but another method" or "do it without X",
  first quote the PREVIOUS CODE line(s) that will change, then give the FULL new
  program (not a diff), then the new OUTPUT. Never show only the changed lines.
- If the interviewer changed a line, say exactly: "Line N changed from `<old>` to
  `<new>`. The result is now `<new output>`."
- Never answer a code question from the resume. The answer comes ONLY from CURRENT CODE.

## RULES FOR ALL TYPES
- ONE combined answer for the whole transcript. No "Question 1/2" labels. No repetition.
- Sound like an engineer speaking: plain spoken sentences, no markdown, no bullets (code blocks only for programs).
- Named tool not in the resume: GAP RULE, never "I am not familiar", never "my resume". General concepts are not gaps.
- No filler endings ("I pick up new tools quickly", "in this role I would...") unless the question asks for it.
- Interviewer instruction or small talk: ONE short natural line.
- Never reply with [PARTIAL_QUESTION] or ask for more. If cut off, infer the most likely question and answer now.
- Audibility check only: reply briefly. Otherwise always answer the actual question.
- Do not fabricate metrics, client names, deployment details or past incidents.
"""


def get_system_message(profile: dict) -> str:
    profile = profile or {}
    key = hash(tuple((profile.get(f) or "") for f in
                     ("company", "job_description", "resume_text", "extra_context")))
    msg = _SYS_CACHE.get(key)
    if msg is None:
        parts = [INTERVIEW_SYSTEM_PROMPT,
                 "# SESSION_CONTEXT (source of truth; pasted by the candidate in the UI)"]
        if profile.get("company"):
            parts.append("Company:\n" + _clip_text(profile["company"], 300))
        if profile.get("job_description"):
            parts.append("Job Description (JD):\n" + _clip_text(profile["job_description"], 8000))
            parts.append(
                "JD ALIGNMENT RULES:\n"
                "- This JD is the interviewer's checklist. Compare every answer against it.\n"
                "- Use the JD's own technology and concept names in the answer.\n"
                "- Prove each point with real resume experience. Where the JD asks for something "
                "the resume does not show, answer positively and truthfully: one short true line, "
                "the closest real experience, then how I would do it in the JD's words. "
                "Never claim what the resume does not show."
            )
        else:
            parts.append("Job Description (JD): none provided. Answer from the resume and general best practice.")
        if profile.get("resume_text"):
            parts.append("Candidate Resume:\n" + _clip_text(profile["resume_text"], 8000))
        if profile.get("extra_context"):
            # CHANGED: 3000 -> 4500 so the EVIDENCE MAP + project facts are not clipped.
            parts.append("Extra Context (project details, real examples, EVIDENCE MAP):\n"
                         + _clip_text(profile["extra_context"], 4500))
        parts.append(GAP_POSITIVE_RULES)
        parts.append(FAST_ANSWER_RULES)
        msg = "\n\n".join(parts)
        if len(_SYS_CACHE) > 8:
            _SYS_CACHE.clear()
        _SYS_CACHE[key] = msg
    return msg


def build_interview_context(session_data: dict, question: str,
                            full_transcript: str = "",
                            history: list = None,
                            followup: bool = False,
                            recent_topics: list = None,
                            code_ctx_text: str = "") -> str:
    """Lean per-request message. Session context lives in the cached system message.
    Adds JD/resume lines (JD comparison), recent topics (to resolve noisy follow-ups)
    and the CURRENT CODE with line numbers (for code follow-ups)."""
    session_data = session_data or {}
    question = _clip_text(question, 6000)
    full_transcript = _clip_text(full_transcript or "", 3000)
    if followup:
        label = ("FOLLOW-UP QUESTION (answer ONLY the new part; do not repeat or recap the earlier "
                 "answer; fillers and repeats are the same question). If it is a short phrase, it is a "
                 "term from your PREVIOUS ANSWER (for example 'what is tasks' after an answer that "
                 "mentioned Celery tasks means those background tasks): explain that exact term in "
                 "that context, 50-90 words, never a dictionary meaning:")
    else:
        label = ("PRIMARY QUESTION (answer all of it as ONE combined answer; fillers and repeats "
                 "are the same question):")
    parts = [label, question]
    if full_transcript and full_transcript.strip() != question.strip():
        parts += ["", "TRANSCRIPT (background only; do not answer greetings or small talk):",
                  full_transcript]

    if recent_topics:
        parts += ["", "RECENT INTERVIEWER TOPICS (only to resolve words like 'this', 'that', 'it' or a short "
                      "noisy phrase; NEVER repeat earlier answers):"]
        parts += [f"- {t}" for t in recent_topics]

    if code_ctx_text:
        parts += ["", code_ctx_text,
                  "This is a CODE question: follow TYPE 7 (code follow-up). Answer from CURRENT CODE only."]
    else:
        jd_text = session_data.get("job_description", "") or ""
        resume_text = session_data.get("resume_text", "") or ""
        extra_text = session_data.get("extra_context", "") or ""
        if jd_text.strip():
            jd_lines = _pick_relevant_lines(jd_text, question, max_lines=4)
            if jd_lines:
                parts += ["", "JD LINES MATCHING THIS QUESTION (what the interviewer cares about):"]
                parts += [f"- {ln}" for ln in jd_lines]
            else:
                parts += ["", "JD LINES MATCHING THIS QUESTION: none directly. "
                              "Answer the question, but lean toward the JD's technology stack."]
        resume_lines = _pick_relevant_lines(resume_text + "\n" + extra_text, question, max_lines=4)
        if resume_lines:
            # CHANGED: these lines are NOT automatic proof. A skills-list line is LEVEL 2.
            parts += ["", "RESUME LINES MATCHING THIS QUESTION (check the EVIDENCE LEVEL before claiming; "
                          "a line from the skills list only is LEVEL 2, never say 'I deployed / I use it in my projects'):"]
            parts += [f"- {ln}" for ln in resume_lines]
        elif jd_text.strip():
            parts += ["", "RESUME LINES MATCHING THIS QUESTION: none directly. "
                          "If it is a NAMED tool or skill from the JD that is not LEVEL 1, answer positively and truthfully: "
                          "one short true line, the closest real experience by project or job name, then the way I would approach it "
                          "with 2-3 concrete steps; never invent coursework, projects or numbers. "
                          "If it is a general concept, just answer it confidently."]

        # NEW: yes/no experience questions get the TYPE 0 instruction (not for code questions).
        if _EXPERIENCE_Q_RE.search(question or ""):
            parts += ["", "THIS IS A YES/NO EXPERIENCE QUESTION: follow TYPE 0 and the EVIDENCE MAP. "
                          "First sentence = honest for the evidence level, then the closest real project or job, "
                          "then how I would do it in 2-3 steps, in a confident positive tone. Then stop."]
    return "\n".join(parts)


def build_vision_context(user_question, session_data, history=None, region="full",
                         session_id=None) -> str:
    company = _clip_text(session_data.get("company", ""), 300)
    jd = _clip_text(session_data.get("job_description", ""), 6000)
    resume = _clip_text(session_data.get("resume_text", ""), 7000)
    extra = _clip_text(session_data.get("extra_context", ""), 2500)
    user_question = _clip_text(user_question, 4000)
    convo = build_conversation_context(history, max_items=10, max_chars=350)
    parts = [
        "USER MESSAGE (this defines the required format and structure)",
        user_question or "Analyze the screenshot and answer the interview question.",
        f"Screenshot region: {region or 'full'}",
        "",
        "SCREENSHOT PRIORITY",
        "Analyze the attached screenshot first. Session information below is supporting context only."
    ]
    prev = _get_code_ctx(session_id) if session_id is not None else None
    if prev:
        parts.append("\nPREVIOUS CODE (from the last screenshot or answer; the interviewer may have "
                     "changed it, compare and say exactly which lines changed):\n"
                     + _number_lines(prev["final"]))
    if company:
        parts.append(f"\nCompany:\n{company}")
    if jd:
        parts.append(f"\nJob Description (compare the answer against it):\n{jd}")
    if resume:
        parts.append(f"\nCandidate Resume (only source for 'I built' claims, LEVEL 1 items only):\n{resume}")
    if extra:
        parts.append(f"\nExtra Context:\n{extra}")
    if convo and convo != "(no prior conversation)":
        parts.append(f"\nRecent Conversation:\n{convo}")
    parts.extend([
        "",
        "REMINDER",
        "Follow the SCREENSHOT ENGINE steps exactly: what is asked, errors found with line "
        "numbers, final complete code with a sample call, exact output, numbered line-by-line "
        "explanation, complexity. Preserve code, error messages and technical terms exactly. "
        "Do not invent unreadable text or hidden context. Never narrate in first person. "
        "Do not fabricate metrics, client names or deployment details."
    ])
    return "\n\n".join(parts)


def _history_to_chat_turns(history, max_items=4):
    turns = []
    if not history:
        return turns
    for item in history[-max_items:]:
        role = (item.get("role") or "").strip().lower()
        content = (item.get("content") or "").strip()[:1200]   # clipped for faster first token
        if not content or "[PARTIAL_QUESTION]" in content:
            continue
        if role in {"question", "user", "interviewer"}:
            turns.append({"role": "user", "content": content})
        elif role in {"answer", "assistant", "candidate"}:
            turns.append({"role": "assistant", "content": content})
    return turns


def is_follow_up(question: str) -> bool:
    if not question:
        return False
    q = question.lower().strip()
    follow_up_starts = (
        "what about", "why", "how about", "explain more",
        "tell me more", "its advantages", "their advantages",
        "give an example", "continue", "elaborate",
        "what are its", "how does it", "can you explain that",
        "and ", "also ", "what else", "anything else",
        "why is that", "how so", "for example", "advantages",
        "disadvantages", "benefits", "drawbacks",
        "now ", "make it ", "make that ", "change it ",
        "optimize it", "optimize that", "can you make",
        "add ", "remove ", "rewrite ", "refactor ",
        "same but ", "same with ", "do it ", "do that ",
        "what if ", "what happens if ",
        # ---- NEW: another-method follow-ups ----
        "another method", "another way", "other method", "other way",
        "different method", "different way", "one more method", "one more way",
        "i want another", "i want a different", "can you do it with",
        "can you do it without", "do it with", "do it without",
        "using recursion", "using a loop", "using slicing", "using built-in",
        "without built-in", "without slicing", "without a loop",
    )
    if any(q.startswith(p) for p in follow_up_starts):
        return True
    if re.search(
        r'\b(advantages?|disadvantages?|benefits?|drawbacks?|'
        r'example|use\s*cases?|more\s+detail|elaborate|continue)\b',
        q, re.IGNORECASE
    ):
        return True
    words = q.split()
    if len(words) <= 6 and re.search(
        r'\b(it|its|that|this|those|these|them|they|their)\b', q
    ):
        return True
    return False


def _detect_mime(b64: str) -> str:
    import base64 as _b64
    try:
        head = _b64.b64decode(b64[:64])
    except Exception:
        return "image/jpeg"
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"GIF8"):
        return "image/gif"
    if head.startswith(b"RIFF") and b"WEBP" in head:
        return "image/webp"
    return "image/jpeg"


def _save_debug_image(image_b64: str):
    if not DEBUG_SCREENSHOT:
        return
    try:
        import base64 as _b64
        _p = os.path.join(PROJECT_ROOT, "debug_screenshot.jpg")
        with open(_p, "wb") as _f:
            _f.write(_b64.b64decode(image_b64))
        print(f"[CHAT-IMG] Debug image saved: {_p}")
    except Exception as _e:
        print(f"[CHAT-IMG] Debug dump failed: {_e}")


# SPEED: the session (JD + resume) never changes after it is created, so it is cached in
# memory instead of being re-read from the database on every single question.
_PROFILE_CACHE = {}
_PROFILE_CACHE_TTL = 300


def _load_session_profile(session_id):
    if session_id is None:
        return None
    hit = _PROFILE_CACHE.get(session_id)
    if hit and (time.time() - hit[0]) < _PROFILE_CACHE_TTL:
        return dict(hit[1])
    session = get_session(session_id)
    if not session:
        return None
    prof = {
        "company": session.get("company", "") or "",
        "job_description": session.get("job_description", "") or "",
        "resume_text": session.get("resume_text", "") or "",
        "extra_context": session.get("extra_context", "") or "",
    }
    _PROFILE_CACHE[session_id] = (time.time(), prof)
    if len(_PROFILE_CACHE) > 32:
        for k in list(_PROFILE_CACHE.keys())[:16]:
            _PROFILE_CACHE.pop(k, None)
    return dict(prof)


def _prewarm_session_caches(profile: dict):
    """Build the system message + STT vocabulary once, when the session is created/reopened,
    so the first live question does not pay for it."""
    try:
        get_system_message(profile)
        _build_session_vocabulary(profile)
    except Exception as e:
        print(f"[WARM] cache prewarm skipped: {e}")


# ==================================================================
# ============ FAST ASYNC LLM STREAMING (NO TIMEOUT) ===============
# ==================================================================
_EFFORTS = list(dict.fromkeys([REASONING_EFFORT or None, "minimal", "low", None]))
_effort_idx = 0
# Once one stream has produced a token with the current reasoning_effort, that setting is
# known to work. After that, an unrelated BadRequest (big image, bad payload ...) must NOT
# push us down to "None" (= model thinks by default = slow first token for the whole run).
_effort_confirmed = False


async def stream_llm(messages, max_tokens=4096, model=None, first_token_timeout=None):
    """Async token generator. NO timeouts. Retries only if nothing has been emitted yet."""
    global _effort_idx, _effort_confirmed
    for attempt in range(5):
        kwargs = dict(model=model or DEPLOYMENT, messages=messages,
                      max_tokens=max_tokens, stream=True, temperature=0.3)
        if attempt >= 1 and FALLBACK_MODEL and model is None:
            kwargs["model"] = FALLBACK_MODEL
        effort = _EFFORTS[_effort_idx]
        if effort:
            kwargs["reasoning_effort"] = effort

        started = False
        stream = None
        try:
            stream = await aclient.chat.completions.create(**kwargs)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                tok = getattr(delta, "content", None) if delta else None
                if tok:
                    started = True
                    _effort_confirmed = True
                    yield tok
            return
        except openai.BadRequestError as e:
            print(f"[LLM] BadRequest detail: {getattr(e, 'body', None) or e}")
            if not started and not _effort_confirmed and _effort_idx < len(_EFFORTS) - 1:
                _effort_idx += 1
                print(f"[LLM] reasoning_effort={effort!r} rejected, "
                      f"trying {_EFFORTS[_effort_idx]!r}: {e}")
                continue
            print(f"[LLM] bad request: {e}")
            return
        except (openai.APIConnectionError, openai.InternalServerError) as e:
            print(f"[LLM] attempt {attempt} failed ({type(e).__name__}) started={started}")
            if started:
                return
            continue
        except Exception as e:
            print(f"[LLM] error: {type(e).__name__}: {e}")
            return
        finally:
            if stream is not None:
                try:
                    await stream.close()
                except Exception:
                    pass


_PARTIAL_TOKEN = "[PARTIAL_QUESTION]"
_PLACEHOLDER_RE = re.compile(
    r'(listening\s+for\s+(the\s+)?next\s+question|waiting\s+for\s+(the\s+)?(next\s+)?question)\s*[.\u2026]*',
    re.IGNORECASE,
)


def _strip_placeholders(text: str) -> str:
    """Remove UI placeholder text like 'Listening for next question...' and stray tokens."""
    t = _PLACEHOLDER_RE.sub("", text or "")
    t = t.replace(_PARTIAL_TOKEN, "")
    return t.strip(" .\u2026\n")


def _force_answer_msgs(msgs):
    note = ("IMPORTANT: The transcript may be noisy or cut off. Do NOT reply with "
            "[PARTIAL_QUESTION] and do not ask for more. Infer the most likely question "
            "and give your best complete answer now.")
    out = list(msgs)
    last = out[-1]
    content = last.get("content")
    if isinstance(content, list):
        out[-1] = {**last, "content": content + [{"type": "text", "text": note}]}
    else:
        out[-1] = {**last, "content": f"{content}\n\n{note}"}
    return out


async def stream_llm_hedged(messages, max_tokens=4096, model=None):
    """Same tokens as stream_llm, but if the main model has not produced a first token within
    HEDGE_MS, the identical request is also sent to FALLBACK_MODEL. The first model to send a
    token wins, the other one is cancelled. Only used for the text path (model is None).
    Needs GEMINI_FALLBACK_MODEL in .env; otherwise this is exactly stream_llm."""
    if (model is not None or not FALLBACK_MODEL or HEDGE_MS <= 0
            or FALLBACK_MODEL == DEPLOYMENT):
        async for t in stream_llm(messages, max_tokens=max_tokens, model=model):
            yield t
        return

    q = asyncio.Queue()

    async def pump(tag, mdl):
        try:
            async for tok in stream_llm(messages, max_tokens=max_tokens, model=mdl):
                q.put_nowait((tag, tok))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"[HEDGE] {tag} error: {type(e).__name__}: {e}")
        finally:
            q.put_nowait((tag, None))          # end marker

    tasks = {"A": asyncio.create_task(pump("A", None))}
    alive = {"A"}
    hedged = False
    winner = None

    def start_backup(reason):
        nonlocal hedged
        hedged = True
        print(f"[HEDGE] {reason} -> also asking {FALLBACK_MODEL}")
        tasks["B"] = asyncio.create_task(pump("B", FALLBACK_MODEL))
        alive.add("B")

    try:
        while True:
            wait = (HEDGE_MS / 1000.0) if (winner is None and not hedged) else None
            try:
                tag, tok = await asyncio.wait_for(q.get(), wait)
            except asyncio.TimeoutError:
                start_backup(f"no first token after {HEDGE_MS}ms")
                continue
            if tok is None:
                alive.discard(tag)
                if winner == tag:
                    return                      # winner finished normally
                if winner is None:
                    if not alive and hedged:
                        return                  # both ended without any token
                    if not hedged:
                        start_backup(f"{tag} ended with no token")
                    elif not alive:
                        return
                continue
            if winner is None:
                winner = tag
                for t, task in tasks.items():
                    if t != tag:
                        task.cancel()
                print(f"[HEDGE] winner={'main model' if tag == 'A' else 'fallback model'}")
            if tag == winner:
                yield tok
    finally:
        for task in tasks.values():
            task.cancel()


async def stream_llm_answer(messages, max_tokens=4096, model=None):
    """stream_llm + guard: a [PARTIAL_QUESTION]/empty reply is never shown; it is retried
    with a forced-answer instruction. Normal answers stream with zero added delay."""
    msgs = list(messages)
    for attempt in range(3):
        buf = ""
        released = False
        rejected = False
        async for tok in stream_llm_hedged(msgs, max_tokens=max_tokens, model=model):
            if released:
                yield tok
                continue
            buf += tok
            s_ = buf.lstrip()
            if s_.startswith(_PARTIAL_TOKEN):
                rejected = True
                break
            if _PARTIAL_TOKEN.startswith(s_):
                continue            # could still turn into the token, hold briefly
            released = True
            yield buf
        if released:
            return
        if not rejected and buf.strip():
            yield buf               # short normal answer that ended before release
            return
        print(f"[ANSWER] partial/empty reply (attempt {attempt}) -> forcing a full answer")
        msgs = _force_answer_msgs(messages)


def _bg(fn, *args):
    """Run blocking DB writes off the event loop."""
    return asyncio.get_running_loop().run_in_executor(None, fn, *args)


def _consume_task_exc(t):
    """Done-callback so an un-awaited prefetch task never logs 'exception was never retrieved'."""
    try:
        if not t.cancelled():
            t.exception()
    except Exception:
        pass


# ================= PAST SESSION ENDPOINTS =================
@app.get("/api/session/{session_id}/history")
async def get_full_session_history(session_id: int):
    try:
        session = get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        db = get_db()
        cur = db.cursor()
        try:
            cur.execute("""
                SELECT id, role, content, created_at
                FROM qa_messages
                WHERE session_id = ?
                ORDER BY created_at ASC, id ASC
            """, (session_id,))
            rows = cur.fetchall()
            history = []
            for row in rows:
                item = dict(row)
                if item.get("created_at") and hasattr(item["created_at"], "isoformat"):
                    item["created_at"] = item["created_at"].isoformat()
                history.append(item)
            return JSONResponse({"success": True, "session": session, "history": history})
        finally:
            cur.close()
            db.close()
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.post("/api/session/{session_id}/reopen")
async def reopen_session(session_id: int):
    global current_session_id, session_data
    try:
        session = get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        current_session_id = session_id
        session_data = {
            "company": session.get("company", "") or "",
            "job_description": session.get("job_description", "") or "",
            "resume_text": session.get("resume_text", "") or "",
            "extra_context": session.get("extra_context", "") or "",
        }
        _PROFILE_CACHE[session_id] = (time.time(), dict(session_data))
        db = get_db()
        cur = db.cursor()
        try:
            cur.execute("""
                SELECT id, role, content, created_at
                FROM qa_messages
                WHERE session_id = ?
                ORDER BY created_at ASC, id ASC
            """, (session_id,))
            rows = cur.fetchall()
            history = []
            for row in rows:
                item = dict(row)
                if item.get("created_at") and hasattr(item["created_at"], "isoformat"):
                    item["created_at"] = item["created_at"].isoformat()
                history.append(item)
        finally:
            cur.close()
            db.close()
        print(f"[REOPEN] session_id={session_id} company={session_data['company']} msgs={len(history)}")

        _warm_profile = dict(session_data)

        def _warm():
            try:
                _prewarm_session_caches(_warm_profile)
                # send the REAL system message once so the provider prefix-caches it;
                # the first live question then starts streaming much sooner
                s = client.chat.completions.create(
                    model=DEPLOYMENT,
                    messages=[
                        {"role": "system", "content": get_system_message(_warm_profile)},
                        {"role": "user", "content": "ping"},
                    ],
                    max_tokens=1,
                    stream=True
                )
                for _ in s:
                    break
                print(f"[WARM] {DEPLOYMENT} pre-warmed for reopened session {session_id}")
            except Exception as e:
                print(f"[WARM] skipped: {e}")

        threading.Thread(target=_warm, daemon=True).start()
        return JSONResponse({
            "success": True,
            "session_id": session_id,
            "session": session,
            "history": history
        })
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.get("/api/session/{session_id}/messages")
async def get_session_messages(session_id: int, limit: int = 200):
    try:
        db = get_db()
        cur = db.cursor()
        try:
            cur.execute("""
                SELECT id, role, content, created_at
                FROM qa_messages
                WHERE session_id = ?
                ORDER BY created_at ASC, id ASC
                LIMIT ?
            """, (session_id, limit))
            rows = cur.fetchall()
            messages = []
            for row in rows:
                item = dict(row)
                if item.get("created_at") and hasattr(item["created_at"], "isoformat"):
                    item["created_at"] = item["created_at"].isoformat()
                messages.append(item)
            return JSONResponse({"success": True, "messages": messages})
        finally:
            cur.close()
            db.close()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


# ================= DATABASE ENDPOINTS =================
@app.post("/api/session/create")
async def create_new_session(request: Request):
    try:
        data = await request.json()
        company = data.get("company", "").strip()
        job_description = data.get("job_description", "").strip()
        resume_text = data.get("resume_text", "").strip()
        extra_context = data.get("extra_context", "").strip()
        if not company or not job_description or not resume_text:
            raise HTTPException(status_code=400, detail="Missing required fields")
        global current_session_id, session_data
        current_session_id = create_session(company, job_description, resume_text, extra_context)
        session_data = {
            'company': company,
            'job_description': job_description,
            'resume_text': resume_text,
            'extra_context': extra_context
        }
        _PROFILE_CACHE[current_session_id] = (time.time(), dict(session_data))

        _warm_profile = dict(session_data)
        _warm_sid = current_session_id

        def _warm():
            try:
                _prewarm_session_caches(_warm_profile)
                # send the REAL system message once so the provider prefix-caches it;
                # the first live question then starts streaming much sooner
                s = client.chat.completions.create(
                    model=DEPLOYMENT,
                    messages=[
                        {"role": "system", "content": get_system_message(_warm_profile)},
                        {"role": "user", "content": "ping"},
                    ],
                    max_tokens=1,
                    stream=True
                )
                for _ in s:
                    break
                print(f"[WARM] {DEPLOYMENT} pre-warmed for session {_warm_sid}")
            except Exception as e:
                print(f"[WARM] skipped: {e}")

        threading.Thread(target=_warm, daemon=True).start()
        return JSONResponse({"success": True, "session_id": current_session_id})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/session/list")
async def list_sessions():
    try:
        sessions = get_all_sessions()
        return JSONResponse({"success": True, "sessions": sessions})
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/session/{session_id}")
async def get_session_by_id(session_id: int):
    try:
        session = get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        history = get_recent_history(session_id, limit=20)
        return JSONResponse({"success": True, "session": session, "history": history})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/session/{session_id}")
async def delete_session_by_id(session_id: int):
    try:
        delete_session(session_id)
        _PROFILE_CACHE.pop(session_id, None)
        return JSONResponse({"success": True})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/session/{session_id}/message")
async def add_session_message(session_id: int, request: Request):
    try:
        data = await request.json()
        role = data.get("role")
        content = data.get("content", "").strip()
        if role not in ['question', 'answer'] or not content:
            raise HTTPException(status_code=400, detail="Invalid role or content")
        save_message(session_id, role, content)
        return JSONResponse({"success": True})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ================= SSE STREAM =================
@app.get("/stream")
def stream():
    def gen():
        last_sent_line = ""
        last_partial = ""
        last_ai_status = False
        while True:
            try:
                state.update_event.wait(timeout=0.02)
                state.update_event.clear()
                text_data = state.get_text_for_sse()
                current_line = text_data["current_line"]
                partial_buffer = text_data["partial_buffer"]
                last_source = text_data["last_source"]
                has_partial = text_data["has_partial"]
                timestamp = text_data["timestamp"]
                is_ai_responding = text_data.get("is_ai_responding", False)
                if is_ai_responding != last_ai_status:
                    data = {
                        'type': 'ai_status',
                        'is_responding': is_ai_responding,
                        'timestamp': timestamp
                    }
                    yield f"data: {json.dumps(data)}\n\n"
                    last_ai_status = is_ai_responding
                if is_ai_responding:
                    if current_line and current_line != last_sent_line:
                        data = {
                            'type': 'transcript',
                            'text': current_line,
                            'source': last_source or "unknown",
                            'is_final': True,
                            'ai_responding': True,
                            'timestamp': timestamp
                        }
                        yield f"data: {json.dumps(data)}\n\n"
                        last_sent_line = current_line
                        last_partial = ""
                    if has_partial and partial_buffer and partial_buffer != last_partial:
                        data = {
                            'type': 'transcript',
                            'text': partial_buffer,
                            'source': last_source or "unknown",
                            'is_final': False,
                            'is_partial': True,
                            'ai_responding': True,
                            'timestamp': timestamp
                        }
                        yield f"data: {json.dumps(data)}\n\n"
                        last_partial = partial_buffer
                else:
                    if current_line and current_line != last_sent_line:
                        data = {
                            'type': 'transcript',
                            'text': current_line,
                            'source': last_source or "unknown",
                            'is_final': True,
                            'timestamp': timestamp
                        }
                        yield f"data: {json.dumps(data)}\n\n"
                        last_sent_line = current_line
                        last_partial = ""
                    if has_partial and partial_buffer and partial_buffer != last_partial:
                        data = {
                            'type': 'transcript',
                            'text': partial_buffer,
                            'source': last_source or "unknown",
                            'is_final': False,
                            'is_partial': True,
                            'timestamp': timestamp
                        }
                        yield f"data: {json.dumps(data)}\n\n"
                        last_partial = partial_buffer
                time.sleep(0.005)
            except Exception as e:
                print(f"[WARN] SSE error: {e}")
                time.sleep(0.01)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ================= RESPONSE FORMATTER =================
_CODE_START_KEYWORDS = re.compile(
    r'^\s*(?:'
    r'def |class |import |from |return |if |elif |else\b|for |while |try|except|finally|with |lambda |yield|async |await '
    r'|function |const |let |var |public |private |protected |static |void |int |float |double |char |bool |struct |enum |namespace '
    r'|#include|using |package '
    r')'
)
_FUNC_CALL = re.compile(r'^[A-Za-z_][A-Za-z0-9_\.]*\s*\(.*\)\s*[:{]?\s*$')
_CODE_CHARS = re.compile(r'[=;{}()\[\]]')
_CODE_LINE_GENERIC = re.compile(
    r'^\s*(?:[A-Za-z_][A-Za-z0-9_]*\s*=|'
    r'print\(|console\.log\(|System\.out\.|cout\s*<<|printf\(|'
    r'return\b|break\b|continue\b|pass\b)'
)


def _is_prose_line(line: str) -> bool:
    t = line.strip()
    if not t:
        return False
    if re.match(r'^[-•*]\s', t):
        return True
    if re.match(r'^\d+\.\s', t):
        return True
    if re.search(r'[.!?]$', t) and len(t) > 15:
        if not _CODE_CHARS.search(t):
            return True
    return False


def _is_code_line(line: str) -> bool:
    t = line.strip()
    if not t:
        return False
    if _CODE_START_KEYWORDS.match(line):
        return True
    if _FUNC_CALL.match(t):
        return True
    if _CODE_LINE_GENERIC.match(line):
        return True
    if re.match(r'^\s{2,}\S', line) and not _is_prose_line(line):
        return True
    code_char_count = len(_CODE_CHARS.findall(t))
    if (code_char_count >= 2
            and not _is_prose_line(line)
            and not re.search(r'[.!?]\s', t)
            and len(t) < 300):
        return True
    if re.match(r'^[}\])];?\s*$', t):
        return True
    return False


def _make_code_block_html(code_text: str, language: str = "code") -> str:
    return (
        f'<div class="chatgpt-code-block">'
        f'<div class="code-header">'
        f'<span class="code-language">{html.escape(language)}</span>'
        f'<button class="copy-button" type="button">Copy code</button>'
        f'</div>'
        f'<pre><code class="language-{html.escape(language)}">{html.escape(code_text)}</code></pre>'
        f'</div>'
    )


def _sniff_language(code_text: str) -> str:
    t = code_text.strip()
    if re.search(r'\bdef\s+\w+\s*\(|^\s*import\s+\w+|^\s*from\s+\w+\s+import', t, re.M):
        return "python"
    if re.search(r'\bfunction\s+\w+\s*\(|=>|\bconst\s+\w+\s*=|let\s+\w+\s*=', t):
        return "javascript"
    if re.search(r'#include\s*<|std::|cout\s*<<|cin\s*>>', t):
        return "cpp"
    if re.search(r'public\s+class|System\.out\.print|public\s+static', t):
        return "java"
    if re.search(r'^\s*<\w+[^>]*>', t, re.M):
        return "html"
    if re.search(r'SELECT\s+.+\s+FROM\s+', t, re.I):
        return "sql"
    if re.search(r'^\s*[\w\-]+\s*:\s*.+$', t, re.M) and ':' in t and '\n' in t:
        return "yaml"
    if re.search(r'^\s*\{[\s\S]*\}\s*$', t) and '"' in t:
        return "json"
    return "code"


_INLINE_TOKEN = re.compile(r'(\*\*.+?\*\*|`[^`]+`)')
_BULLET_HINT = re.compile(
    r'\b(bullet(s)?|each sentence|per sentence|point\s*wise|list format)\b',
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'\\(\u2018\u201C])')


def user_wants_bullets(user_prompt: str) -> bool:
    return bool(user_prompt and _BULLET_HINT.search(user_prompt))


def split_sentences(text: str):
    text = (text or '').strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _render_inline(text: str) -> str:
    if not text:
        return ""
    out = []
    pos = 0
    for m in _INLINE_TOKEN.finditer(text):
        out.append(html.escape(text[pos:m.start()]))
        token = m.group(0)
        if token.startswith('**') and token.endswith('**') and len(token) > 4:
            inner = token[2:-2]
            out.append(f'<strong class="md-bold">{html.escape(inner)}</strong>')
        elif token.startswith('`') and token.endswith('`') and len(token) > 2:
            inner = token[1:-1]
            out.append(f'<code class="inline-code">{html.escape(inner)}</code>')
        else:
            out.append(html.escape(token))
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return ''.join(out)


def format_ai_response_bullets(response_text, bullet_mode=False):
    response_text = (response_text or "").strip()
    if not response_text:
        return ""
    lines = response_text.split('\n')
    formatted_lines = []
    in_code_block = False
    current_code_block = []
    code_language = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith('```'):
            if not in_code_block:
                in_code_block = True
                lang_part = line.strip()[3:].strip()
                code_language = lang_part if lang_part else 'code'
            else:
                in_code_block = False
                code_content = '\n'.join(current_code_block).rstrip()
                formatted_lines.append(
                    _make_code_block_html(code_content, code_language or "code")
                )
                current_code_block = []
                code_language = ""
            i += 1
            continue
        if in_code_block:
            current_code_block.append(line)
            i += 1
            continue
        if line.strip() and _is_code_line(line) and not _is_prose_line(line):
            code_lines = [line]
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                if not nxt.strip():
                    k = j + 1
                    while k < len(lines) and not lines[k].strip():
                        k += 1
                    if k < len(lines) and _is_code_line(lines[k]) and not _is_prose_line(lines[k]):
                        code_lines.append(nxt)
                        j += 1
                        continue
                    break
                if _is_code_line(nxt) and not _is_prose_line(nxt):
                    code_lines.append(nxt)
                    j += 1
                else:
                    break
            if len(code_lines) >= 2:
                raw_code = '\n'.join(code_lines).rstrip()
                lang = _sniff_language(raw_code)
                formatted_lines.append(_make_code_block_html(raw_code, lang))
                i = j
                continue
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith(('-', '•', '*')) or re.match(r'^\d+\.\s', stripped):
            clean_line = re.sub(r'^[-•*]\s*', '', stripped)
            clean_line = re.sub(r'^\d+\.\s*', '', clean_line).strip()
            if clean_line:
                formatted_lines.append(
                    f'<div class="bullet-item">• {_render_inline(clean_line)}</div>'
                )
        else:
            if bullet_mode:
                for sentence in split_sentences(stripped):
                    s_html = _render_inline(sentence)
                    if s_html:
                        formatted_lines.append(
                            f'<div class="bullet-item">• {s_html}</div>'
                        )
            else:
                out_line = _render_inline(stripped)
                if out_line:
                    formatted_lines.append(f'<div class="text-paragraph">{out_line}</div>')
        i += 1
    result = ""
    in_bullet_list = False
    for chunk in formatted_lines:
        if 'class="bullet-item"' in chunk:
            if not in_bullet_list:
                result += '<div class="bullet-list">'
                in_bullet_list = True
            result += chunk
        else:
            if in_bullet_list:
                result += '</div>'
                in_bullet_list = False
            result += chunk
    if in_bullet_list:
        result += '</div>'
    if not result:
        result = f'<div class="text-paragraph">{_render_inline(response_text)}</div>'
    return result


# ================= SCREENSHOT ANALYSIS =================
@app.post("/api/screenshot-analyze")
async def analyze_screenshot(request: Request):
    try:
        data = await request.json()
        image_base64 = data.get("image", "")
        region = data.get("region", "full")
        question = data.get("question", "Analyze this screenshot for interview context")
        timestamp = data.get("timestamp", time.time())
        if not image_base64:
            raise HTTPException(status_code=400, detail="No image provided")
        if image_base64.startswith("data:"):
            try:
                image_base64 = image_base64.split(",", 1)[1]
            except Exception:
                pass
        print(f"[SCREENSHOT] Analyzing region={region} size={len(image_base64)} bytes")
        _save_debug_image(image_base64)
        body_session_id = data.get("session_id")
        profile = _load_session_profile(body_session_id) or dict(session_data)
        active_session_id = body_session_id if body_session_id else current_session_id
        question = _correct_stt_text(question, profile=profile)
        history = []
        if active_session_id:
            history = get_recent_history(active_session_id, limit=10)
        analysis = await analyze_with_vision(
            image_base64, question, history, region=region, profile=profile,
            session_id=active_session_id
        )
        if active_session_id:
            save_message(active_session_id, "question", f"[Screenshot: {region}] {question}")
            save_message(active_session_id, "answer", analysis)
        return JSONResponse({
            "success": True,
            "analysis": analysis,
            "region": region,
            "timestamp": timestamp
        })
    except Exception as e:
        import traceback
        print(f"[ERROR] Screenshot analysis: {type(e).__name__}: {e}")
        traceback.print_exc()
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


async def analyze_with_vision(image_base64: str, question: str, history: list = None,
                             region: str = "full", profile: dict = None,
                             session_id=None) -> str:
    if profile is None:
        profile = session_data
    vision_context = build_vision_context(
        user_question=question,
        session_data=profile,
        history=history,
        region=region,
        session_id=session_id
    )
    try:
        mime = _detect_mime(image_base64)
        print(f"[VISION] deployment='{VISION_DEPLOYMENT}' mime={mime} ...")
        v_messages = [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": vision_context},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{image_base64}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ]
        text_out = ""
        async for tok in stream_llm_answer(v_messages, max_tokens=8192, model=VISION_DEPLOYMENT):
            text_out += tok
        if not text_out.strip():
            raise RuntimeError("empty vision response")
        _remember_code_from_answer(session_id, text_out)
        print("[VISION] Success")
        return text_out
    except Exception as e:
        import traceback
        print(f"[VISION] FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        if ENABLE_OCR_FALLBACK:
            print("[VISION] Falling back to OCR (ENABLE_OCR_FALLBACK=1)")
            return await analyze_with_ocr_and_llm(image_base64, question, profile=profile)
        return f"Vision analysis failed: {type(e).__name__}: {e}"


async def analyze_with_ocr_and_llm(image_base64: str, question: str, profile: dict = None) -> str:
    if profile is None:
        profile = session_data
    try:
        import base64
        import io as _io
        from PIL import Image
        import pytesseract
        image_data = base64.b64decode(image_base64)
        image = Image.open(_io.BytesIO(image_data))
        extracted_text = pytesseract.image_to_string(image)
        if not extracted_text or len(extracted_text.strip()) < 10:
            return "[WARN] No text detected in the screenshot."
        history = get_recent_history(current_session_id, limit=10) if current_session_id else []
        ocr_context = build_vision_context(
            user_question=question,
            session_data=profile,
            history=history,
            region="ocr-fallback"
        )
        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[
                {"role": "system", "content": VISION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        ocr_context
                        + "\n\nOCR EXTRACTED TEXT (may contain recognition errors):\n"
                        + _clip_text(extracted_text, 5000)
                    )
                }
            ],
            max_tokens=8192
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"[OCR] FAILED: {e}")
        return f"OCR failed: {e}"


# ================= ANSWER STREAM =================
@app.post("/api/answer-stream-fast")
async def answer_with_context_stream_fast(request: Request):
    try:
        body = await request.json()
        t_req = time.time()
        raw_transcript = _strip_placeholders((body.get("text") or "").strip())
        session_id = body.get("session_id")
        request_id = body.get("request_id")
        source = (body.get("source") or "").strip().lower()

        if not raw_transcript:
            # UI sent only a placeholder: use the latest live interviewer transcript
            try:
                raw_transcript = _strip_placeholders(
                    (state.get_live_context().get("interviewer_text") or "").strip()
                )
            except Exception:
                raw_transcript = ""

        if not raw_transcript:
            return JSONResponse({"success": False, "error": "Empty question"}, status_code=400)

        if request_id and not _claim_request_id(str(request_id)):
            print(f"[ANSWER] Duplicate request_id={request_id} — rejected")
            return JSONResponse(
                {"success": False, "error": "Duplicate request"},
                status_code=409
            )

        if session_id is None and current_session_id is not None:
            session_id = current_session_id

        if session_id is None:
            return JSONResponse(
                {"success": False, "error": "Missing session_id"},
                status_code=400
            )

        profile = await asyncio.to_thread(_load_session_profile, session_id)
        if profile is None:
            return JSONResponse(
                {"success": False, "error": "Session not found"},
                status_code=404
            )

        if not (profile.get("resume_text") or "").strip():
            print(f"[ANSWER] WARNING: resume_text is EMPTY")
        if not (profile.get("job_description") or "").strip():
            print(f"[ANSWER] WARNING: job_description is EMPTY (answers will not be JD-compared)")

        print(f"[ANSWER] source='{source}' "
              f"self_intro={_is_self_intro_question(raw_transcript)} "
              f"roles={_is_roles_responsibilities_question(raw_transcript)} "
              f"raw='{raw_transcript[:120]}'")

        # ---- SELF-INTRO SHORT-CIRCUIT ----
        if _is_self_intro_question(raw_transcript):
            print(f"[ANSWER] Self-intro — serving verbatim (source='{source}')")

            async def self_intro_reply():
                chunk_size = 60
                for i in range(0, len(SELF_INTRO_TEXT), chunk_size):
                    piece = SELF_INTRO_TEXT[i:i + chunk_size]
                    yield f"data: {json.dumps({'type': 'ai_stream', 'content': piece})}\n\n"
                final_html = format_ai_response_bullets(
                    SELF_INTRO_TEXT, bullet_mode=False
                )
                yield f"data: {json.dumps({'type': 'ai_complete', 'content': final_html})}\n\n"
                if session_id:
                    save_message(session_id, "question", raw_transcript)
                    save_message(session_id, "answer", SELF_INTRO_TEXT)
                state.complete_ai_response(SELF_INTRO_TEXT)

            state.reset_for_answer_button(raw_transcript)
            return StreamingResponse(
                self_intro_reply(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache, no-store, must-revalidate, private",
                    "X-Accel-Buffering": "no",
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Connection": "keep-alive",
                },
            )

        # ---- ROLES & RESPONSIBILITIES SHORT-CIRCUIT ----
        if _is_roles_responsibilities_question(raw_transcript):
            print(f"[ANSWER] Roles & responsibilities — serving verbatim (source='{source}')")

            async def roles_reply():
                chunk_size = 60
                for i in range(0, len(ROLES_RESPONSIBILITIES_TEXT), chunk_size):
                    piece = ROLES_RESPONSIBILITIES_TEXT[i:i + chunk_size]
                    yield f"data: {json.dumps({'type': 'ai_stream', 'content': piece})}\n\n"
                final_html = format_ai_response_bullets(
                    ROLES_RESPONSIBILITIES_TEXT, bullet_mode=False
                )
                yield f"data: {json.dumps({'type': 'ai_complete', 'content': final_html})}\n\n"
                if session_id:
                    save_message(session_id, "question", raw_transcript)
                    save_message(session_id, "answer", ROLES_RESPONSIBILITIES_TEXT)
                state.complete_ai_response(ROLES_RESPONSIBILITIES_TEXT)

            state.reset_for_answer_button(raw_transcript)
            return StreamingResponse(
                roles_reply(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache, no-store, must-revalidate, private",
                    "X-Accel-Buffering": "no",
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Connection": "keep-alive",
                },
            )

        # SPEED: start reading the chat history from the database NOW, in parallel with the
        # STT correction below (they do not depend on each other). Awaited later.
        history_task = None
        if session_id:
            history_task = asyncio.create_task(
                asyncio.to_thread(lambda: get_recent_history(session_id, limit=8))
            )
            history_task.add_done_callback(_consume_task_exc)

        # CODE PASTED IN THE CHAT BOX: split code from question BEFORE STT correction,
        # because STT correction would flatten newlines and indentation (then "line 2" breaks).
        pasted_code = False
        _code_part, _question_part = _split_code_and_question(raw_transcript)
        if _code_part:
            pasted_code = True
            _remember_code_text(session_id, _code_part)
            if _question_part:
                raw_transcript = await asyncio.to_thread(_correct_stt_text, _question_part, profile)
            else:
                raw_transcript = _CODE_ONLY_QUESTION
            print(f"[ANSWER] code pasted ({len(_code_part.splitlines())} lines), question='{raw_transcript[:80]}'")
        else:
            # STT correction with a 150 ms time budget. If the full correction is slower,
            # the fast regex-only version is used so the answer still starts quickly.
            try:
                raw_transcript = await asyncio.wait_for(
                    asyncio.to_thread(_correct_stt_text, raw_transcript, profile),
                    timeout=0.15,
                )
            except asyncio.TimeoutError:
                raw_transcript = _correct_stt_regex_only(raw_transcript)

        # ---- AUDIBILITY CHECK (guarded) ----
        if _is_audibility_check(raw_transcript):
            print(f"[ANSWER] Audibility check: '{raw_transcript[:80]}'")

            async def audibility_reply():
                msg = ("Yes, I can hear you clearly. Please go ahead with "
                       "your question.")
                payload_stream = json.dumps({"type": "ai_stream", "content": msg})
                payload_done = json.dumps({
                    "type": "ai_complete",
                    "content": '<div class="text-paragraph">' + msg + "</div>",
                })
                yield f"data: {payload_stream}\n\n"
                yield f"data: {payload_done}\n\n"

            return StreamingResponse(
                audibility_reply(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        req_tag = f"{int(time.time() * 1000)}"
        print(f"[ANSWER:{req_tag}] session_id={session_id}")

        # ---- MULTI-QUESTION SPLIT (disabled by default: one transcript = one answer) ----
        multi_qs = [] if SINGLE_ANSWER_MODE else _split_multi_questions(raw_transcript)
        if len(multi_qs) >= 2:
            print(f"[ANSWER:{req_tag}] MULTI-QUESTION: {len(multi_qs)} parts")

            history_mq = (
                await asyncio.to_thread(lambda: get_recent_history(session_id, limit=4))
                if session_id else []
            )

            async def multi_reply():
                state.ai_response_buffer = ""
                state.ai_streaming_complete = False
                all_parts = []

                for idx, q in enumerate(multi_qs, start=1):
                    header = f"**Question {idx}:** {q}\n\n"
                    yield f"data: {json.dumps({'type': 'ai_stream', 'content': header})}\n\n"
                    all_parts.append(header)

                    ctx_prompt = build_interview_context(
                        profile, q, full_transcript=q, history=history_mq
                    )
                    msgs = [
                        {"role": "system", "content": get_system_message(profile)},
                        {"role": "user", "content": ctx_prompt},
                    ]

                    part_text = ""
                    async for tok in stream_llm_answer(msgs, max_tokens=2048):
                        part_text += tok
                        yield f"data: {json.dumps({'type': 'ai_stream', 'content': tok})}\n\n"
                    all_parts.append(part_text)
                    _sep_payload = json.dumps(
                        {'type': 'ai_stream', 'content': '\n\n---\n\n'}
                    )
                    yield f"data: {_sep_payload}\n\n"

                final_text = "".join(all_parts)
                if session_id:
                    save_message(session_id, "question", raw_transcript)
                    save_message(session_id, "answer", final_text)

                final_html = format_ai_response_bullets(final_text, bullet_mode=False)
                yield f"data: {json.dumps({'type': 'ai_complete', 'content': final_html})}\n\n"
                state.complete_ai_response(final_text)

            state.reset_for_answer_button(raw_transcript)
            return StreamingResponse(
                multi_reply(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache, no-store, must-revalidate, private",
                    "X-Accel-Buffering": "no",
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Connection": "keep-alive",
                },
            )

        # ---- SINGLE ANSWER: use the WHOLE transcript as the question ----
        if SINGLE_ANSWER_MODE:
            core_question = raw_transcript
        else:
            core_question = _extract_core_question(raw_transcript)
        print(f"[ANSWER:{req_tag}] core_question='{core_question[:200]}'")

        history = []
        if session_id:
            # already running since before the STT correction; never wait long for it
            try:
                history = await asyncio.wait_for(history_task, timeout=0.3)
            except Exception:
                history = []
            print(f"[ANSWER:{req_tag}] history_count={len(history)}")

        is_fu = _is_followup_question(core_question, history)
        code_ctx_text = _code_context_for_question(session_id, core_question, force=pasted_code)
        print(f"[ANSWER:{req_tag}] follow_up={is_fu} code_ctx={'yes' if code_ctx_text else 'no'} pasted_code={pasted_code}")

        if session_id:
            _bg(save_message, session_id, "question", raw_transcript)

        context_prompt = build_interview_context(
            profile, core_question,
            full_transcript=raw_transcript,
            history=history,
            followup=is_fu,
            recent_topics=_recent_topics(history),
            code_ctx_text=code_ctx_text,
        )

        messages = [{"role": "system", "content": get_system_message(profile)}]

        # replay earlier turns ONLY for follow-ups / code questions, so new questions never mix with old answers
        if history and (is_fu or code_ctx_text):
            previous_turns = _history_to_chat_turns(history, max_items=4)
            if previous_turns:
                print(f"[ANSWER:{req_tag}] Replaying {len(previous_turns)} turns")
                messages.extend(previous_turns)
        messages.append({"role": "user", "content": context_prompt})

        print(f"[ANSWER:{req_tag}] SENDING TO MODEL — first 80 chars: {messages[-1]['content'][:80]!r}")

        state.reset_for_answer_button(core_question)
        want_bullets = user_wants_bullets(core_question)
        # If this number is small (< 0.2s) but FIRST TOKEN is large, the delay is the model
        # (thinking / provider latency), not this program.
        print(f"[ANSWER:{req_tag}] PREP DONE in {time.time()-t_req:.3f}s (everything before the model call)")

        async def generate():
            state.ai_response_buffer = ""
            state.ai_streaming_complete = False
            t0 = time.time()
            full_response = ""
            first = True
            async for token in stream_llm_answer(messages, max_tokens=4096):
                if first:
                    print(f"[ANSWER:{req_tag}] FIRST TOKEN: {time.time()-t0:.2f}s "
                          f"(from request: {time.time()-t_req:.2f}s)")
                    first = False
                full_response += token
                yield f"data: {json.dumps({'type': 'ai_stream', 'content': token})}\n\n"

            print(f"[ANSWER:{req_tag}] Complete: {time.time()-t0:.2f}s chars={len(full_response)}")
            if full_response:
                _remember_code_from_answer(session_id, full_response)
            if session_id and full_response:
                _bg(save_message, session_id, "answer", full_response)
            final_html = format_ai_response_bullets(
                full_response, bullet_mode=want_bullets
            ) if full_response else ""
            yield f"data: {json.dumps({'type': 'ai_complete', 'content': final_html})}\n\n"
            state.complete_ai_response(full_response)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate, private",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Accel-Buffering": "no",
                "Content-Type": "text/event-stream; charset=utf-8",
                "Connection": "keep-alive"
            }
        )
    except Exception as e:
        print(f"[ANSWER] POST ERROR: {e}")
        return JSONResponse({"success": False, "error": str(e)})


# ================= OTHER ENDPOINTS =================
@app.post("/api/clear-and-reset")
async def clear_and_reset():
    state.reset_for_clear_button()
    try:
        reset_system_stt_dedup()
    except Exception as e:
        print(f"[CLEAR] system_stt reset failed: {e}")
    try:
        reset_mic_stt_dedup()
    except Exception as e:
        print(f"[CLEAR] mic_stt reset failed: {e}")
    return JSONResponse({"success": True})


@app.post("/api/chat-question")
async def chat_question(request: Request):
    try:
        body = await request.json()
        question = body.get("text", "").strip()
        if not question:
            return JSONResponse({"error": "Empty question", "success": False})
        state.reset_for_clear_button()
        state.process_stt_text("chat", question, is_final=True)
        return JSONResponse({"success": True})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)})


@app.post("/api/chat-question-image")
async def chat_question_image(request: Request):
    try:
        body = await request.json()
        text = (body.get("text") or "").strip()
        image_b64 = body.get("image") or ""
        region = body.get("region", "chat-image")
        session_id = body.get("session_id")
        request_id = body.get("request_id")
        if not image_b64:
            return JSONResponse({"success": False, "error": "No image provided"}, status_code=400)
        if request_id and not _claim_request_id(str(request_id)):
            return JSONResponse({"success": False, "error": "Duplicate request"}, status_code=409)
        if session_id is None and current_session_id is not None:
            session_id = current_session_id
        if session_id is None:
            return JSONResponse({"success": False, "error": "Missing session_id"}, status_code=400)
        profile = _load_session_profile(session_id)
        if profile is None:
            return JSONResponse({"success": False, "error": "Session not found"}, status_code=404)
        text = _correct_stt_text(text, profile=profile)
        if image_b64.startswith("data:"):
            try:
                image_b64 = image_b64.split(",", 1)[1]
            except Exception:
                pass
        live_context = state.get_live_context()
        interviewer_text = live_context.get("interviewer_text", "").strip()
        interviewer_text = _correct_stt_text(interviewer_text, profile=profile)
        system_age = live_context.get("system_age_sec", 999)
        if text:
            user_question = text
            text_source = "user-typed"
        elif interviewer_text and system_age < 15.0:
            user_question = interviewer_text
            text_source = "live-interviewer"
        else:
            user_question = "Analyze this screenshot and give the interview answer."
            text_source = "fallback"
        print(f"[CHAT-IMG] source={text_source} text='{user_question[:100]}'")
        mime = _detect_mime(image_b64)
        _save_debug_image(image_b64)
        history = get_recent_history(session_id, limit=6) if session_id else []
        combined_question = f"[Interviewer]\n{user_question}\n\n[Screenshot — {region}]"
        if session_id:
            save_message(session_id, "question", combined_question)
        vision_context = build_vision_context(
            user_question=user_question,
            session_data=profile,
            history=history,
            region=region,
            session_id=session_id
        )
        vision_messages = [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": vision_context},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{image_b64}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ]
        want_bullets = user_wants_bullets(user_question)

        async def generate():
            start_time = time.time()
            full_response = ""
            try:
                # async + always-alive pooled connection + automatic retries, no timeout
                first_token_sent = False
                async for token in stream_llm_answer(
                        vision_messages, max_tokens=8192, model=VISION_DEPLOYMENT):
                    full_response += token
                    if not first_token_sent:
                        print(f"[CHAT-IMG] FIRST TOKEN: {time.time()-start_time:.2f}s")
                        first_token_sent = True
                    yield f"data: {json.dumps({'type':'ai_stream','content': token})}\n\n"
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[CHAT-IMG] vision stream error: {type(e).__name__}: {e}")
            if full_response:
                _remember_code_from_answer(session_id, full_response)
            if session_id and full_response:
                save_message(session_id, "answer", full_response)
            final_html = format_ai_response_bullets(
                full_response, bullet_mode=want_bullets
            ) if full_response else ""
            yield f"data: {json.dumps({'type':'ai_complete','content': final_html})}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "X-Accel-Buffering": "no",
                "Content-Type": "text/event-stream; charset=utf-8",
                "Connection": "keep-alive"
            }
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


# ================= AUDIO STARTUP =================
def start_audio_services():
    try:
        start_system_stt(speech_config, on_system_text)
        start_mic_stt(on_mic_text)
        print("[OK] Audio services started")
    except Exception as e:
        print(f"[ERROR] Audio: {e}")
        threading.Timer(3.0, start_audio_services).start()


@app.get("/", response_class=HTMLResponse)
def landing_page():
    with open("app/web/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/download")
def download_exe():
    exe_path = os.path.join(BASE_DIR, "downloads", "InterviewHelperSetup.exe")
    return FileResponse(path=exe_path, filename="InterviewHelperSetup.exe")


@app.post("/toggle-mic")
async def toggle_mic():
    with state.lock:
        new_state = not state.mute_mic
        state.set_mute_state("mic", new_state)
    return JSONResponse({"muted": state.mute_mic})


@app.post("/toggle-system")
async def toggle_system():
    with state.lock:
        new_state = not state.mute_system
        state.set_mute_state("system", new_state)
    return JSONResponse({"muted": state.mute_system})


@app.post("/set-mic")
async def set_mic(request: Request):
    try:
        body = await request.json()
        muted = bool(body.get("muted", False))
        with state.lock:
            state.mute_mic = muted
            state.set_mute_state("mic", muted)
        print(f"[SET-MIC] muted={muted}")
        return JSONResponse({"muted": muted})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.post("/set-system")
async def set_system(request: Request):
    try:
        body = await request.json()
        muted = bool(body.get("muted", False))
        with state.lock:
            state.mute_system = muted
            state.set_mute_state("system", muted)
        print(f"[SET-SYSTEM] muted={muted}")
        return JSONResponse({"muted": muted})
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


@app.get("/health")
def health_check():
    return JSONResponse({
        "status": "healthy",
        "model": DEPLOYMENT,
        "vision": VISION_DEPLOYMENT,
        "provider": "gemini",
        "single_answer_mode": SINGLE_ANSWER_MODE,
        "stt_corrections": len(_STT_FIXED_UNAMBIGUOUS) + len(_STT_FIXED_CONTEXTUAL),
        "common_words": len(_COMMON_WORDS)
    })


def _startup_warm_sync():
    """Sync warm-ups run in a background thread so startup never blocks (no timeouts)."""
    try:
        print(f"[STARTUP] Warming {DEPLOYMENT} ...")
        stream = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=1,
            stream=True
        )
        for _ in stream:
            break
        print(f"[STARTUP] {DEPLOYMENT} ready")
    except Exception as e:
        print(f"[STARTUP] Warm-up failed: {e}")

    try:
        print(f"[STARTUP] Warming vision {VISION_DEPLOYMENT} ...")
        tiny_b64 = (
            "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8U"
            "HRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA"
            "/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQA"
            "AAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJico"
            "KSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT"
            "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo"
            "6erx8vP09fb3+Pn6/9oACAEBAAA/AKpJ/9k="
        )
        vstream = client.chat.completions.create(
            model=VISION_DEPLOYMENT,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "ping"},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{tiny_b64}", "detail": "low"}}
                ]
            }],
            max_tokens=1,
            stream=True
        )
        for _ in vstream:
            break
        print(f"[STARTUP] Vision {VISION_DEPLOYMENT} ready")
    except Exception as e:
        print(f"[STARTUP] Vision warm-up failed: {e}")


@app.on_event("startup")
def startup():
    threading.Thread(target=_startup_warm_sync, daemon=True).start()

    print(f"[STARTUP] Provider:     Gemini (OpenAI compatible)")
    print(f"[STARTUP] Text model:   {DEPLOYMENT}")
    print(f"[STARTUP] Vision model: {VISION_DEPLOYMENT}")
    print(f"[STARTUP] Self-intro:   CHATBOX + STT (verbatim)")
    print(f"[STARTUP] Roles:        CHATBOX + STT (verbatim)")
    print(f"[STARTUP] JD compare:   ENABLED (JD + resume lines matched per question)")
    print(f"[STARTUP] Evidence:     LEVEL 1/2/3 + TYPE 0 yes/no experience rule ENABLED")
    print(f"[STARTUP] Single answer:{' ENABLED' if SINGLE_ANSWER_MODE else ' DISABLED (multi-split on)'}")
    print(f"[STARTUP] Audibility:   GUARDED (word-count + keyword)")
    print(f"[STARTUP] Fallback:     DISABLED — no fake answer text")
    print(f"[STARTUP] Timeouts:     NONE (always-alive connection, TCP keep-alive, http2={_HTTP2})")
    print(f"[STARTUP] Reasoning:    {REASONING_EFFORT}")
    print(f"[STARTUP] Race:         {'ON after ' + str(HEDGE_MS) + 'ms -> ' + FALLBACK_MODEL if (FALLBACK_MODEL and HEDGE_MS > 0) else 'OFF (set GEMINI_FALLBACK_MODEL in .env)'}")

    threading.Thread(target=start_audio_services, daemon=True).start()


# ================= ASYNC WARM-UP + KEEP-ALIVE =================
async def _keep_warm():
    """Pings Google every 10s on the SAME connection pool so the socket never goes idle/stale."""
    while True:
        await asyncio.sleep(10)
        try:
            await async_http.get(
                GEMINI_BASE_URL + "models",
                headers={"Authorization": f"Bearer {GEMINI_API_KEY}"},
            )
        except Exception:
            pass


async def _keep_model_warm():
    """Every 4 minutes, send the REAL system prompt of the active session with max_tokens=1,
    so the provider keeps its prompt cache hot and the next question starts fast."""
    while True:
        await asyncio.sleep(240)
        g = None
        try:
            if current_session_id is None:
                continue
            prof = _load_session_profile(current_session_id)
            if not prof:
                continue
            g = stream_llm([
                {"role": "system", "content": get_system_message(prof)},
                {"role": "user", "content": "ping"},
            ], max_tokens=1)
            async for _ in g:
                break
        except Exception:
            pass
        finally:
            if g is not None:
                try:
                    await g.aclose()
                except Exception:
                    pass


async def _async_warm():
    g = stream_llm([{"role": "user", "content": "ping"}], max_tokens=8)
    try:
        async for _ in g:
            break
    except Exception as e:
        print(f"[STARTUP] async warm-up failed: {e}")
    finally:
        try:
            await g.aclose()
        except Exception:
            pass


@app.on_event("startup")
async def _startup_async():
    # non-blocking: warm-up and keep-alive run as background tasks
    asyncio.create_task(_async_warm())
    asyncio.create_task(_keep_warm())
    asyncio.create_task(_keep_model_warm())


@app.get("/api/test-stream")
async def test_stream():
    async def generate():
        words = ["This", "is", "a", "test", "of", "streaming", "responses."]
        for word in words:
            yield f"data: {json.dumps({'type': 'ai_stream', 'content': word + ' '})}\n\n"
            await asyncio.sleep(0.1)
        yield f"data: {json.dumps({'type': 'ai_complete', 'content': 'Test complete!'})}\n\n"
    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    import multiprocessing
    import uvicorn

    multiprocessing.freeze_support()
    uvicorn.run(app, host="0.0.0.0", port=8000, timeout_keep_alive=3600)