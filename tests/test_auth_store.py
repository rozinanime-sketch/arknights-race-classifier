"""Direct tests for the SQLite/Argon2 auth store."""

from __future__ import annotations

import asyncio
import time

from app.auth_store import AuthStore
from app.config import Settings


def _settings(tmp_path) -> Settings:
    return Settings(
        auth_db_path=tmp_path / "auth.db",
        auth_username="alice",
        auth_password="correct horse battery staple",
        jwt_secret="unit-test-secret-that-is-long-enough",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8_192,
        argon2_parallelism=1,
        log_level="WARNING",
    )


def test_bootstrap_authenticate_and_disable(tmp_path) -> None:
    async def run() -> None:
        store = AuthStore(_settings(tmp_path))
        await store.initialize()
        try:
            user = await store.get_user_by_username("alice")
            assert user is not None
            assert user.is_active

            assert await store.authenticate("alice", "wrong") is None
            assert await store.authenticate("missing", "wrong") is None
            assert await store.authenticate("alice", "correct horse battery staple")

            await store.set_active(user.id, False)
            assert await store.authenticate("alice", "correct horse battery staple") is None
        finally:
            await store.close()

    asyncio.run(run())


def test_refresh_rotation_is_atomic(tmp_path) -> None:
    async def run() -> None:
        store = AuthStore(_settings(tmp_path))
        await store.initialize()
        try:
            user = await store.get_user_by_username("alice")
            assert user is not None
            now = int(time.time())
            await store.store_refresh(
                jti="old",
                user_id=user.id,
                token_hash=AuthStore.hash_token("old-token"),
                expires_at=now + 60,
            )
            assert await store.consume_refresh(
                jti="old",
                token_hash=AuthStore.hash_token("old-token"),
                new_jti="new",
                now=now,
            )
            assert not await store.consume_refresh(
                jti="old",
                token_hash=AuthStore.hash_token("old-token"),
                new_jti="newer",
                now=now,
            )
            record = await store.get_refresh("old")
            assert record is not None
            assert record.revoked_at is not None
            assert record.replaced_by == "new"
        finally:
            await store.close()

    asyncio.run(run())


def test_access_revocation(tmp_path) -> None:
    async def run() -> None:
        store = AuthStore(_settings(tmp_path))
        await store.initialize()
        try:
            now = int(time.time())
            assert not await store.is_access_revoked("jti-1", now=now)
            await store.revoke_access("jti-1", now + 60)
            assert await store.is_access_revoked("jti-1", now=now)
            assert not await store.is_access_revoked("jti-1", now=now + 120)
        finally:
            await store.close()

    asyncio.run(run())


def test_duplicate_user_is_rejected(tmp_path) -> None:
    async def run() -> None:
        store = AuthStore(_settings(tmp_path))
        await store.initialize()
        try:
            try:
                await store.create_user("alice", "another password")
            except ValueError as exc:
                assert "already exists" in str(exc)
            else:
                raise AssertionError("duplicate user was accepted")
        finally:
            await store.close()

    asyncio.run(run())
