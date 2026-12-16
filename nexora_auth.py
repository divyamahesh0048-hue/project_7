"""SQLite-backed account and per-user data store for Nexora AI."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import smtplib
import sqlite3
import ssl
from email.message import EmailMessage
from pathlib import Path
from datetime import datetime, timedelta, timezone

_DB_PATH = Path(os.environ.get("NEXORA_DB", Path(os.environ.get("MARGINALIA_DATA", "marginalia_data")) / "nexora.sqlite3"))
_ITERATIONS = 310_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(_DB_PATH, timeout=20)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    return db


def init_db() -> None:
    with _connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY, username TEXT NOT NULL COLLATE NOCASE UNIQUE,
            email TEXT NOT NULL COLLATE NOCASE UNIQUE, display_name TEXT NOT NULL,
            salt BLOB NOT NULL, password_hash BLOB NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS profiles (
            user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            data TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
            query TEXT, sources TEXT NOT NULL DEFAULT '[]', attachments TEXT NOT NULL DEFAULT '[]',
            error INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_messages_user_chat ON messages(user_id, conversation_id, id);
        CREATE TABLE IF NOT EXISTS files (
            user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            doc_id TEXT NOT NULL, name TEXT NOT NULL, type TEXT, size INTEGER NOT NULL,
            chunks INTEGER NOT NULL, source_url TEXT, added TEXT,
            PRIMARY KEY(user_id, doc_id)
        );
        CREATE TABLE IF NOT EXISTS settings (
            user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            data TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS password_resets (
            email TEXT PRIMARY KEY COLLATE NOCASE, code_hash TEXT NOT NULL, expires_at TEXT NOT NULL
        );
        """)
        columns = {row["name"] for row in db.execute("PRAGMA table_info(messages)")}
        if "attachments" not in columns:
            db.execute("ALTER TABLE messages ADD COLUMN attachments TEXT NOT NULL DEFAULT '[]'")


def _password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS, dklen=32)


def create_account(username: str, email: str, password: str, display_name: str = "") -> tuple[bool, str, dict | None]:
    username, email = username.strip(), email.strip().lower()
    if len(username) < 3 or len(username) > 40 or not all(c.isalnum() or c in "._-" for c in username):
        return False, "Username must be 3–40 letters, numbers, dots, dashes or underscores.", None
    if "@" not in email or len(email) > 254:
        return False, "Enter a valid email address.", None
    if len(password) < 10 or not any(c.isalpha() for c in password) or not any(c.isdigit() for c in password):
        return False, "Use at least 10 characters with a letter and a number.", None
    salt = secrets.token_bytes(16)
    uid = secrets.token_urlsafe(18)
    try:
        with _connect() as db:
            db.execute("INSERT INTO users(id,username,email,display_name,salt,password_hash,created_at) VALUES(?,?,?,?,?,?,?)",
                       (uid, username, email, (display_name.strip() or username)[:80], salt, _password_hash(password, salt), _now()))
        return True, "Account created.", {"id": uid, "username": username, "email": email, "display_name": display_name.strip() or username}
    except sqlite3.IntegrityError:
        return False, "That username or email is already registered.", None


def authenticate(username_or_email: str, password: str) -> dict | None:
    with _connect() as db:
        row = db.execute("SELECT * FROM users WHERE username=? OR email=?",
                         (username_or_email.strip(), username_or_email.strip().lower())).fetchone()
    if not row:
        hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), b"nexora-unknown-user", _ITERATIONS, dklen=32)
        return None
    actual = _password_hash(password, row["salt"])
    if not hmac.compare_digest(actual, row["password_hash"]):
        return None
    return {"id": row["id"], "username": row["username"], "email": row["email"], "display_name": row["display_name"]}


def get_or_create_local_user() -> dict:
    """Return the persistent single-user profile used when the login gate is disabled."""
    username = "local_guest"
    email = "local_guest@nexora.invalid"
    with _connect() as db:
        row = db.execute("SELECT id,username,email,display_name FROM users WHERE username=?", (username,)).fetchone()
        if row:
            return dict(row)
        user_id = "local-" + secrets.token_urlsafe(18)
        salt = secrets.token_bytes(16)
        password_hash = _password_hash(secrets.token_urlsafe(48), salt)
        display_name = "Nexora User"
        db.execute("INSERT INTO users(id,username,email,display_name,salt,password_hash,created_at) VALUES(?,?,?,?,?,?,?)",
                   (user_id, username, email, display_name, salt, password_hash, _now()))
        return {"id": user_id, "username": username, "email": email, "display_name": display_name}


def load_profile(user_id: str) -> dict | None:
    with _connect() as db:
        row = db.execute("SELECT data FROM profiles WHERE user_id=?", (user_id,)).fetchone()
    return json.loads(row["data"]) if row else None


def save_profile(user_id: str, profile: dict) -> None:
    serialized = json.dumps(profile, ensure_ascii=False)
    now = _now()
    with _connect() as db:
        db.execute("INSERT INTO profiles(user_id,data,updated_at) VALUES(?,?,?) ON CONFLICT(user_id) DO UPDATE SET data=excluded.data,updated_at=excluded.updated_at",
                   (user_id, serialized, now))
        db.execute("DELETE FROM messages WHERE user_id=?", (user_id,))
        for cid, conv in profile.get("conversations", {}).items():
            for msg in conv.get("messages", []):
                if msg.get("role") in {"user", "assistant"}:
                    db.execute("INSERT INTO messages(user_id,conversation_id,role,content,query,sources,attachments,error,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                               (user_id, cid, msg["role"], str(msg.get("content", "")), msg.get("query"),
                                json.dumps(msg.get("sources", []), ensure_ascii=False),
                                json.dumps(msg.get("attachments", []), ensure_ascii=False),
                                int(bool(msg.get("error"))), now))


def sync_files(user_id: str, documents: dict) -> None:
    with _connect() as db:
        db.execute("DELETE FROM files WHERE user_id=?", (user_id,))
        db.executemany("INSERT INTO files(user_id,doc_id,name,type,size,chunks,source_url,added) VALUES(?,?,?,?,?,?,?,?)",
                       [(user_id, doc.get("id", did), doc.get("name", "Untitled"), doc.get("type", ""),
                         int(doc.get("size", 0)), int(doc.get("chunks", 0)), doc.get("url"), doc.get("added"))
                        for did, doc in documents.items()])


def save_settings(user_id: str, settings: dict) -> None:
    with _connect() as db:
        db.execute("INSERT INTO settings(user_id,data,updated_at) VALUES(?,?,?) ON CONFLICT(user_id) DO UPDATE SET data=excluded.data,updated_at=excluded.updated_at",
                   (user_id, json.dumps(settings, ensure_ascii=False), _now()))


def load_settings(user_id: str) -> dict:
    with _connect() as db:
        row = db.execute("SELECT data FROM settings WHERE user_id=?", (user_id,)).fetchone()
    return json.loads(row["data"]) if row else {}


def request_password_reset(email: str) -> bool:
    email = email.strip().lower()
    with _connect() as db:
        row = db.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
    if not row:
        return True  # Do not reveal whether an account exists.
    host = os.environ.get("SMTP_HOST", "").strip()
    sender = os.environ.get("SMTP_FROM", "").strip()
    if not host or not sender:
        raise RuntimeError("Password reset email is not configured. Set SMTP_HOST and SMTP_FROM on the server.")
    code = f"{secrets.randbelow(1_000_000):06d}"
    expires = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat()
    digest = hashlib.sha256((row["id"] + code).encode()).hexdigest()
    with _connect() as db:
        db.execute("INSERT INTO password_resets(email,code_hash,expires_at) VALUES(?,?,?) ON CONFLICT(email) DO UPDATE SET code_hash=excluded.code_hash,expires_at=excluded.expires_at",
                   (email, digest, expires))
    message = EmailMessage()
    message["Subject"] = "Your Nexora AI password reset code"
    message["From"] = sender
    message["To"] = email
    message.set_content(f"Your Nexora AI password reset code is {code}. It expires in 15 minutes.")
    port = int(os.environ.get("SMTP_PORT", "587"))
    with smtplib.SMTP(host, port, timeout=15) as server:
        server.starttls(context=ssl.create_default_context())
        user = os.environ.get("SMTP_USER", "").strip()
        if user:
            server.login(user, os.environ.get("SMTP_PASSWORD", ""))
        server.send_message(message)
    return True


def reset_password(email: str, code: str, new_password: str) -> tuple[bool, str]:
    email = email.strip().lower()
    if len(new_password) < 10 or not any(c.isalpha() for c in new_password) or not any(c.isdigit() for c in new_password):
        return False, "Use at least 10 characters with a letter and a number."
    with _connect() as db:
        row = db.execute("SELECT u.id,r.code_hash,r.expires_at FROM password_resets r JOIN users u ON u.email=r.email WHERE r.email=?",
                         (email,)).fetchone()
        if not row or datetime.fromisoformat(row["expires_at"]) < datetime.now(timezone.utc):
            return False, "The code is invalid or expired. Request a new one."
        digest = hashlib.sha256((row["id"] + code.strip()).encode()).hexdigest()
        if not hmac.compare_digest(digest, row["code_hash"]):
            return False, "The code is invalid or expired. Request a new one."
        salt = secrets.token_bytes(16)
        db.execute("UPDATE users SET salt=?,password_hash=? WHERE id=?", (salt, _password_hash(new_password, salt), row["id"]))
        db.execute("DELETE FROM password_resets WHERE email=?", (email,))
    return True, "Password updated. You can sign in now."


def update_display_name(user_id: str, display_name: str) -> None:
    value = display_name.strip()[:80]
    with _connect() as db:
        db.execute("UPDATE users SET display_name=? WHERE id=?", (value, user_id))
