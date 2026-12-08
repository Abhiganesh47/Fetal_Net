"""Local accounts, sessions, audit events, and analysis history."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

PASSWORD_ITERATIONS = 310_000
SESSION_HOURS = 12
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]{3,32}$")


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def timestamp(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def hash_password(password: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    validate_password(password)
    password_salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), password_salt, PASSWORD_ITERATIONS
    )
    return password_salt, digest


def validate_password(password: str) -> None:
    if len(password) < 12:
        raise ValueError("Passwords must contain at least 12 characters.")
    if len(password) > 1024:
        raise ValueError("Passwords must contain 1024 characters or fewer.")


def validate_username(username: str) -> str:
    value = username.strip()
    if not USERNAME_PATTERN.fullmatch(value):
        raise ValueError("Use a 3–32 character username with letters, numbers, dots, dashes, or underscores.")
    return value


class AccountStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
                    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    last_login_at TEXT
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    csrf_hash TEXT NOT NULL,
                    csrf_token TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sessions_user_id ON sessions(user_id);
                CREATE TABLE IF NOT EXISTS login_attempts (
                    username TEXT NOT NULL,
                    client_key TEXT NOT NULL,
                    failures INTEGER NOT NULL DEFAULT 0,
                    locked_until TEXT,
                    PRIMARY KEY (username, client_key)
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_id TEXT,
                    actor_username TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS analysis_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL REFERENCES users(id),
                    username TEXT NOT NULL,
                    file_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    model TEXT NOT NULL,
                    top_class TEXT NOT NULL,
                    top_score REAL NOT NULL,
                    classes_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS analysis_history_created_at
                    ON analysis_history(created_at DESC);
                CREATE INDEX IF NOT EXISTS analysis_history_user_id
                    ON analysis_history(user_id, id DESC);
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            session_columns = {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}
            if "csrf_token" not in session_columns:
                db.execute("ALTER TABLE sessions ADD COLUMN csrf_token TEXT NOT NULL DEFAULT ''")

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def has_users(self) -> bool:
        with closing(self.connect()) as db:
            return db.execute("SELECT EXISTS(SELECT 1 FROM users)").fetchone()[0] == 1

    def create_initial_admin(self, username: str, password: str) -> dict:
        username = validate_username(username)
        salt, password_hash = hash_password(password)
        with closing(self.connect()) as db, db:
            if db.execute("SELECT EXISTS(SELECT 1 FROM users)").fetchone()[0]:
                raise ValueError("An account already exists; initial administrator setup is only available for an empty account store.")
            user_id = uuid.uuid4().hex
            db.execute(
                "INSERT INTO users (id, username, password_salt, password_hash, role) VALUES (?, ?, ?, ?, 'admin')",
                (user_id, username, salt, password_hash),
            )
            return {"id": user_id, "username": username, "role": "admin", "active": True}

    def create_user(self, username: str, password: str, role: str = "user") -> dict:
        username = validate_username(username)
        if role not in {"admin", "user"}:
            raise ValueError("Role must be admin or user.")
        salt, password_hash = hash_password(password)
        user_id = uuid.uuid4().hex
        try:
            with closing(self.connect()) as db, db:
                db.execute(
                    "INSERT INTO users (id, username, password_salt, password_hash, role) VALUES (?, ?, ?, ?, ?)",
                    (user_id, username, salt, password_hash, role),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError("That username is already in use.") from exc
        return {"id": user_id, "username": username, "role": role, "active": True}

    def authenticate(
        self, username: str, password: str, client_key: str
    ) -> tuple[dict, str, str] | None:
        normalized = validate_username(username).casefold()
        if len(password) > 1024:
            raise ValueError("Passwords must contain 1024 characters or fewer.")
        now = timestamp(utc_now())
        with closing(self.connect()) as db, db:
            attempt = db.execute(
                "SELECT failures, locked_until FROM login_attempts WHERE username = ? COLLATE NOCASE AND client_key = ?",
                (normalized, client_key),
            ).fetchone()
            if attempt and attempt["locked_until"] and attempt["locked_until"] > now:
                raise PermissionError("Too many sign-in attempts. Try again in 15 minutes.")

            row = db.execute(
                "SELECT id, username, password_salt, password_hash, role, active FROM users WHERE username = ? COLLATE NOCASE",
                (normalized,),
            ).fetchone()
            if row is None:
                salt = b"fetalnet-dummy-salt"
                expected = hashlib.pbkdf2_hmac(
                    "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
                )
                hmac.compare_digest(expected, b"\x00" * len(expected))
                valid = False
            else:
                candidate = hashlib.pbkdf2_hmac(
                    "sha256", password.encode("utf-8"), row["password_salt"], PASSWORD_ITERATIONS
                )
                valid = hmac.compare_digest(candidate, row["password_hash"])

            if row is None or not valid or not row["active"]:
                failures = (attempt["failures"] if attempt else 0) + 1
                locked_until = timestamp(utc_now() + timedelta(minutes=15)) if failures >= 8 else None
                db.execute(
                    """INSERT INTO login_attempts (username, client_key, failures, locked_until)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(username, client_key) DO UPDATE SET
                           failures = excluded.failures, locked_until = excluded.locked_until""",
                    (normalized, client_key, failures, locked_until),
                )
                return None

            db.execute(
                "DELETE FROM login_attempts WHERE username = ? COLLATE NOCASE AND client_key = ?",
                (normalized, client_key),
            )
            db.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, row["id"]))
            token = secrets.token_urlsafe(32)
            csrf_token = secrets.token_urlsafe(32)
            expires_at = timestamp(utc_now() + timedelta(hours=SESSION_HOURS))
            db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            db.execute(
                "INSERT INTO sessions (token_hash, user_id, csrf_hash, csrf_token, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    hashlib.sha256(token.encode("ascii")).hexdigest(),
                    row["id"],
                    hashlib.sha256(csrf_token.encode("ascii")).hexdigest(),
                    csrf_token,
                    now,
                    expires_at,
                ),
            )
            user = {"id": row["id"], "username": row["username"], "role": row["role"]}
            return user, token, csrf_token

    def session(self, token: str | None) -> tuple[dict, str] | None:
        if not token:
            return None
        token_hash = hashlib.sha256(token.encode("ascii", "ignore")).hexdigest()
        now = timestamp(utc_now())
        with closing(self.connect()) as db, db:
            row = db.execute(
                """SELECT users.id, users.username, users.role, sessions.token_hash, sessions.csrf_hash,
                          sessions.csrf_token
                   FROM sessions JOIN users ON users.id = sessions.user_id
                   WHERE sessions.token_hash = ? AND sessions.expires_at > ? AND users.active = 1""",
                (token_hash, now),
            ).fetchone()
            if row is None:
                db.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                return None
            csrf_token = row["csrf_token"]
            if not csrf_token:
                csrf_token = secrets.token_urlsafe(32)
                db.execute(
                    "UPDATE sessions SET csrf_hash = ?, csrf_token = ? WHERE token_hash = ?",
                    (hashlib.sha256(csrf_token.encode("ascii")).hexdigest(), csrf_token, token_hash),
                )
            return {"id": row["id"], "username": row["username"], "role": row["role"]}, csrf_token

    def identity(self, token: str | None) -> dict | None:
        if not token:
            return None
        token_hash = hashlib.sha256(token.encode("ascii", "ignore")).hexdigest()
        with closing(self.connect()) as db:
            row = db.execute(
                """SELECT users.id, users.username, users.role
                   FROM sessions JOIN users ON users.id = sessions.user_id
                   WHERE sessions.token_hash = ? AND sessions.expires_at > ? AND users.active = 1""",
                (token_hash, timestamp(utc_now())),
            ).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "username": row["username"], "role": row["role"]}

    def check_csrf(self, token: str | None, csrf_token: str | None) -> bool:
        if not token or not csrf_token:
            return False
        token_hash = hashlib.sha256(token.encode("ascii", "ignore")).hexdigest()
        csrf_hash = hashlib.sha256(csrf_token.encode("ascii", "ignore")).hexdigest()
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT csrf_hash FROM sessions WHERE token_hash = ? AND expires_at > ?",
                (token_hash, timestamp(utc_now())),
            ).fetchone()
        return bool(row and hmac.compare_digest(row["csrf_hash"], csrf_hash))

    def logout(self, token: str | None) -> None:
        if not token:
            return
        token_hash = hashlib.sha256(token.encode("ascii", "ignore")).hexdigest()
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def change_password(
        self, user_id: str, current_password: str, new_password: str, session_token: str
    ) -> bool:
        salt, password_hash = hash_password(new_password)
        token_hash = hashlib.sha256(session_token.encode("ascii", "ignore")).hexdigest()
        with closing(self.connect()) as db, db:
            row = db.execute(
                "SELECT password_salt, password_hash FROM users WHERE id = ? AND active = 1",
                (user_id,),
            ).fetchone()
            if row is None:
                return False
            candidate = hashlib.pbkdf2_hmac(
                "sha256", current_password.encode("utf-8"), row["password_salt"], PASSWORD_ITERATIONS
            )
            if not hmac.compare_digest(candidate, row["password_hash"]):
                return False
            db.execute(
                "UPDATE users SET password_salt = ?, password_hash = ? WHERE id = ?",
                (salt, password_hash, user_id),
            )
            db.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (user_id, token_hash))
            return True

    def reset_password(self, user_id: str, new_password: str) -> dict:
        salt, password_hash = hash_password(new_password)
        with closing(self.connect()) as db, db:
            row = db.execute("SELECT id, username FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise KeyError("User not found.")
            db.execute(
                "UPDATE users SET password_salt = ?, password_hash = ? WHERE id = ?",
                (salt, password_hash, user_id),
            )
            db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            return {"id": row["id"], "username": row["username"]}

    def users(self) -> list[dict]:
        with closing(self.connect()) as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id, username, role, active, created_at, last_login_at FROM users ORDER BY username COLLATE NOCASE"
                )
            ]

    def update_user(self, user_id: str, *, role: str | None = None, active: bool | None = None) -> dict:
        if role is not None and role not in {"admin", "user"}:
            raise ValueError("Role must be admin or user.")
        with closing(self.connect()) as db, db:
            row = db.execute("SELECT id, username, role, active FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise KeyError("User not found.")
            new_role = role if role is not None else row["role"]
            new_active = int(active) if active is not None else row["active"]
            removes_admin = row["role"] == "admin" and row["active"] and (
                new_role != "admin" or not new_active
            )
            if removes_admin:
                active_admins = db.execute(
                    "SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1"
                ).fetchone()[0]
                if active_admins <= 1:
                    raise ValueError("At least one active administrator must remain.")
            db.execute("UPDATE users SET role = ?, active = ? WHERE id = ?", (new_role, new_active, user_id))
            if not new_active or new_role != row["role"]:
                db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            return {
                "id": row["id"],
                "username": row["username"],
                "role": new_role,
                "active": bool(new_active),
            }

    def add_audit_event(
        self, actor_id: str | None, actor_username: str, action: str, details: dict | None = None
    ) -> None:
        payload = json.dumps(details or {}, ensure_ascii=False, separators=(",", ":"))
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO audit_events (actor_id, actor_username, action, details_json) VALUES (?, ?, ?, ?)",
                (actor_id, actor_username, action, payload),
            )

    def audit_events(self, limit: int = 200) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT actor_username, action, details_json, created_at FROM audit_events ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            return [
                {
                    "actor": row["actor_username"],
                    "action": row["action"],
                    "details": json.loads(row["details_json"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def record_analysis(
        self, user: dict, file: dict, result: dict, checkpoint_name: str
    ) -> None:
        classes = result["classes"]
        if not classes:
            raise ValueError("Inference returned no class scores.")
        top = max(classes, key=lambda item: item["probability"])
        with closing(self.connect()) as db, db:
            db.execute(
                """INSERT INTO analysis_history
                   (user_id, username, file_id, file_name, model, top_class, top_score, classes_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user["id"],
                    user["username"],
                    file["id"],
                    file["name"],
                    result["model"],
                    top["label"],
                    float(top["probability"]),
                    json.dumps(classes, ensure_ascii=False, separators=(",", ":")),
                ),
            )
        if user["role"] == "admin":
            self.add_audit_event(user["id"], user["username"], "analysis.run", {
                "file": file["name"],
                "checkpoint": checkpoint_name,
            })

    def analysis_history(self, *, user_id: str | None = None, limit: int = 200) -> list[dict]:
        query = """SELECT username, file_name, model, top_class, top_score, classes_json, created_at
                   FROM analysis_history"""
        parameters: tuple = ()
        if user_id is not None:
            query += " WHERE user_id = ?"
            parameters = (user_id,)
        query += " ORDER BY id DESC LIMIT ?"
        parameters += (limit,)
        with closing(self.connect()) as db:
            return [
                {
                    "username": row["username"],
                    "file_name": row["file_name"],
                    "model": row["model"],
                    "top_class": row["top_class"],
                    "top_score": row["top_score"],
                    "classes": json.loads(row["classes_json"]),
                    "created_at": row["created_at"],
                }
                for row in db.execute(query, parameters)
            ]

    def setting(self, key: str) -> str | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None

    def set_setting(self, key: str, value: str) -> None:
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO app_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def overview(self) -> dict:
        with closing(self.connect()) as db:
            return {
                "users": db.execute("SELECT COUNT(*) FROM users").fetchone()[0],
                "active_users": db.execute("SELECT COUNT(*) FROM users WHERE active = 1").fetchone()[0],
                "analyses": db.execute("SELECT COUNT(*) FROM analysis_history").fetchone()[0],
                "files": db.execute("SELECT COUNT(*) FROM files").fetchone()[0],
            }


class WorkspaceStore:
    """Persistent settings and analysis history for the single-user web workspace."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS workspace_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    model TEXT NOT NULL,
                    top_class TEXT NOT NULL,
                    top_score REAL NOT NULL,
                    classes_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def setting(self, key: str) -> str | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None

    def set_setting(self, key: str, value: str) -> None:
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO app_settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def record_analysis(self, file: dict, result: dict) -> None:
        classes = result["classes"]
        if not classes:
            raise ValueError("Inference returned no class scores.")
        top = max(classes, key=lambda item: item["probability"])
        with closing(self.connect()) as db, db:
            db.execute(
                """INSERT INTO workspace_history
                   (file_id, file_name, model, top_class, top_score, classes_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    file["id"],
                    file["name"],
                    result["model"],
                    top["label"],
                    float(top["probability"]),
                    json.dumps(classes, ensure_ascii=False, separators=(",", ":")),
                ),
            )

    def analysis_history(self, limit: int = 200) -> list[dict]:
        with closing(self.connect()) as db:
            tables = {
                row["name"]
                for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            query = """SELECT file_name, model, top_class, top_score, classes_json, created_at
                       FROM workspace_history"""
            if "analysis_history" in tables:
                query = (
                    """SELECT file_name, model, top_class, top_score, classes_json, created_at
                       FROM analysis_history
                       UNION ALL """
                    + query
                )
            rows = db.execute(
                "SELECT * FROM (" + query + ") ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            return [
                {
                    "file_name": row["file_name"],
                    "model": row["model"],
                    "top_class": row["top_class"],
                    "top_score": row["top_score"],
                    "classes": json.loads(row["classes_json"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]
