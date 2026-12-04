#!/usr/bin/env python3
"""Manage SQLite users without exposing password hashes.

Examples:
    python scripts/manage_users.py list
    python scripts/manage_users.py add --username alice
    python scripts/manage_users.py reset-password --username alice
    python scripts/manage_users.py disable --username alice
    python scripts/manage_users.py revoke-tokens --username alice
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.auth_store import AuthStore  # noqa: E402
from app.config import Settings  # noqa: E402


def _password(explicit: str | None) -> str:
    if explicit:
        return explicit
    first = getpass.getpass("Password: ")
    second = getpass.getpass("Repeat password: ")
    if first != second:
        raise SystemExit("Passwords do not match")
    if not first:
        raise SystemExit("Password must not be empty")
    return first


async def _run(args: argparse.Namespace) -> int:
    settings = Settings()
    store = AuthStore(settings)
    await store.initialize(bootstrap=False)
    try:
        if args.command == "list":
            for user in await store.list_users():
                status = "active" if user.is_active else "disabled"
                print(f"{user.id:4d}  {user.username:32s}  {status}")
            return 0

        if args.command == "add":
            password = _password(args.password)
            user_id = await store.create_user(args.username, password)
            print(f"created user {args.username!r} with id={user_id}")
            return 0

        user = await store.get_user_by_username(args.username)
        if user is None:
            print(f"user {args.username!r} not found", file=sys.stderr)
            return 2

        if args.command == "disable":
            await store.set_active(user.id, False)
            await store.revoke_all_refresh(user.id)
            print(f"disabled user {args.username!r}")
        elif args.command == "enable":
            await store.set_active(user.id, True)
            print(f"enabled user {args.username!r}")
        elif args.command == "reset-password":
            await store.set_password(user.id, _password(args.password))
            await store.revoke_all_refresh(user.id)
            print(f"password reset for {args.username!r}; refresh tokens revoked")
        elif args.command == "revoke-tokens":
            await store.revoke_all_refresh(user.id)
            print(f"refresh tokens revoked for {args.username!r}")
        return 0
    finally:
        await store.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list")

    for name in ("add", "disable", "enable", "reset-password", "revoke-tokens"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--username", required=True)
        if name in {"add", "reset-password"}:
            sub.add_argument("--password", default=None)

    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
