"""SQLite user store with Argon2 password hashes and refresh-token records."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from .config import Settings

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS refresh_tokens (
    jti TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL,
    issued_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    revoked_at INTEGER,
    replaced_by TEXT
);

CREATE INDEX IF NOT EXISTS idx_refresh_user ON refresh_tokens(user_id);
CREATE INDEX IF NOT EXISTS idx_refresh_expires ON refresh_tokens(expires_at);

CREATE TABLE IF NOT EXISTS revoked_access_tokens (
    jti TEXT PRIMARY KEY,
    expires_at INTEGER NOT NULL,
    revoked_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_revoked_access_expires ON revoked_access_tokens(expires_at);
"""


@dataclass(frozen=True, slots=True)
class UserRecord:
    id: int
    username: str
    password_hash: str
    is_active: bool


@dataclass(frozen=True, slots=True)
class RefreshRecord:
    jti: str
    user_id: int
    token_hash: str
    issued_at: int
    expires_at: int
    revoked_at: int | None
    replaced_by: str | None


class AuthStoreError(RuntimeError):
    pass


class AuthStore:
    def __init__(self, settings: Settings, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("app.auth_store")
        self._db: aiosqlite.Connection | None = None
        self._hasher = PasswordHasher(
            time_cost=settings.argon2_time_cost,
            memory_cost=settings.argon2_memory_cost_kib,
            parallelism=settings.argon2_parallelism,
        )
        self._dummy_hash: str | None = None
        self._revoked_cache: dict[str, int] = {}

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise AuthStoreError("Auth database is not initialized")
        return self._db

    async def initialize(self, *, bootstrap: bool = True) -> None:
        path = Path(self._settings.auth_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(path)
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(SCHEMA)
        await self._db.commit()

        # A real hash for a dummy password makes "unknown user" and "wrong
        # password" take comparable time.
        self._dummy_hash = await asyncio.to_thread(self._hasher.hash, "dummy-password")
        await self.cleanup()
        if bootstrap:
            await self.ensure_bootstrap()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def healthcheck(self) -> bool:
        """Cheap readiness probe for the SQLite store."""
        try:
            cursor = await self.db.execute("SELECT 1")
            row = await cursor.fetchone()
            await cursor.close()
            return row is not None
        except Exception:  # noqa: BLE001 - readiness must not raise
            return False

    async def cleanup(self) -> None:
        now = int(time.time())
        await self.db.execute(
            "DELETE FROM refresh_tokens "
            "WHERE expires_at < ? OR (revoked_at IS NOT NULL AND revoked_at < ?)",
            (now, now - 7 * 24 * 60 * 60),
        )
        await self.db.execute(
            "DELETE FROM revoked_access_tokens WHERE expires_at < ?",
            (now,),
        )
        await self.db.commit()

    async def ensure_bootstrap(self) -> None:
        existing = await self.get_user_by_username(self._settings.auth_username)
        if existing is not None:
            return
        await self.create_user(
            self._settings.auth_username,
            self._settings.auth_password,
            is_active=True,
        )
        self._logger.warning(
            "bootstrap_user_created",
            extra={"event": "security_warning", "setting": "BOOTSTRAP_USER"},
        )

    async def get_user_by_username(self, username: str) -> UserRecord | None:
        cursor = await self.db.execute(
            "SELECT id, username, password_hash, is_active FROM users WHERE username = ?",
            (username,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        return self._user_from_row(row)

    async def get_user_by_id(self, user_id: int) -> UserRecord | None:
        cursor = await self.db.execute(
            "SELECT id, username, password_hash, is_active FROM users WHERE id = ?",
            (user_id,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        return self._user_from_row(row)

    @staticmethod
    def _user_from_row(row: Any) -> UserRecord | None:
        if row is None:
            return None
        return UserRecord(
            id=int(row["id"]),
            username=str(row["username"]),
            password_hash=str(row["password_hash"]),
            is_active=bool(row["is_active"]),
        )

    async def create_user(
        self,
        username: str,
        password: str,
        *,
        is_active: bool = True,
    ) -> int:
        if not username or not password:
            raise ValueError("Username and password must not be empty")
        password_hash = await asyncio.to_thread(self._hasher.hash, password)
        try:
            cursor = await self.db.execute(
                "INSERT INTO users(username, password_hash, is_active, created_at) "
                "VALUES (?, ?, ?, ?)",
                (username, password_hash, int(is_active), int(time.time())),
            )
            await self.db.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"User already exists: {username}") from exc
        if cursor.lastrowid is None:
            raise AuthStoreError("Failed to create user")
        return int(cursor.lastrowid)

    async def authenticate(self, username: str, password: str) -> UserRecord | None:
        user = await self.get_user_by_username(username)
        if user is None:
            assert self._dummy_hash is not None
            await asyncio.to_thread(self._verify_hash, self._dummy_hash, password)
            return None
        if not user.is_active:
            return None
        try:
            valid = await asyncio.to_thread(self._verify_hash, user.password_hash, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return None
        if not valid:
            return None
        if await asyncio.to_thread(self._hasher.check_needs_rehash, user.password_hash):
            await self.set_password(user.id, password)
        return user

    def _verify_hash(self, stored_hash: str, password: str) -> bool:
        try:
            return bool(self._hasher.verify(stored_hash, password))
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    async def set_password(self, user_id: int, password: str) -> None:
        password_hash = await asyncio.to_thread(self._hasher.hash, password)
        await self.db.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (password_hash, user_id),
        )
        await self.db.commit()

    async def set_active(self, user_id: int, active: bool) -> None:
        await self.db.execute(
            "UPDATE users SET is_active = ? WHERE id = ?",
            (int(active), user_id),
        )
        await self.db.commit()

    async def list_users(self) -> list[UserRecord]:
        cursor = await self.db.execute(
            "SELECT id, username, password_hash, is_active FROM users ORDER BY id"
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return [user for row in rows if (user := self._user_from_row(row)) is not None]

    async def store_refresh(
        self,
        *,
        jti: str,
        user_id: int,
        token_hash: str,
        expires_at: int,
    ) -> None:
        await self.db.execute(
            """
            INSERT INTO refresh_tokens(jti, user_id, token_hash, issued_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (jti, user_id, token_hash, int(time.time()), expires_at),
        )
        await self.db.commit()

    async def get_refresh(self, jti: str) -> RefreshRecord | None:
        cursor = await self.db.execute(
            """
            SELECT jti, user_id, token_hash, issued_at, expires_at, revoked_at, replaced_by
            FROM refresh_tokens WHERE jti = ?
            """,
            (jti,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            return None
        return RefreshRecord(
            jti=str(row["jti"]),
            user_id=int(row["user_id"]),
            token_hash=str(row["token_hash"]),
            issued_at=int(row["issued_at"]),
            expires_at=int(row["expires_at"]),
            revoked_at=int(row["revoked_at"]) if row["revoked_at"] is not None else None,
            replaced_by=str(row["replaced_by"]) if row["replaced_by"] else None,
        )

    async def consume_refresh(
        self,
        *,
        jti: str,
        token_hash: str,
        new_jti: str,
        now: int,
    ) -> bool:
        """Atomically revoke a refresh token and mark its replacement."""
        cursor = await self.db.execute(
            """
            UPDATE refresh_tokens
            SET revoked_at = ?, replaced_by = ?
            WHERE jti = ? AND token_hash = ? AND revoked_at IS NULL AND expires_at > ?
            """,
            (now, new_jti, jti, token_hash, now),
        )
        await self.db.commit()
        return cursor.rowcount == 1

    async def revoke_refresh(self, jti: str, *, now: int | None = None) -> None:
        await self.db.execute(
            "UPDATE refresh_tokens SET revoked_at = ? WHERE jti = ? AND revoked_at IS NULL",
            (now or int(time.time()), jti),
        )
        await self.db.commit()

    async def revoke_all_refresh(self, user_id: int) -> None:
        await self.db.execute(
            "UPDATE refresh_tokens SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
            (int(time.time()), user_id),
        )
        await self.db.commit()

    async def revoke_access(self, jti: str, expires_at: int) -> None:
        now = int(time.time())
        await self.db.execute(
            """
            INSERT INTO revoked_access_tokens(jti, expires_at, revoked_at)
            VALUES (?, ?, ?)
            ON CONFLICT(jti) DO UPDATE SET expires_at = excluded.expires_at
            """,
            (jti, expires_at, now),
        )
        await self.db.commit()
        self._revoked_cache[jti] = expires_at
        await self.cleanup()

    async def is_access_revoked(self, jti: str, *, now: int | None = None) -> bool:
        now = now or int(time.time())
        cached_until = self._revoked_cache.get(jti)
        if cached_until is not None:
            if cached_until > now:
                return True
            self._revoked_cache.pop(jti, None)
        cursor = await self.db.execute(
            "SELECT 1 FROM revoked_access_tokens WHERE jti = ? AND expires_at > ?",
            (jti, now),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is not None:
            self._revoked_cache[jti] = now + 3600
            return True
        return False

    @staticmethod
    def hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()
