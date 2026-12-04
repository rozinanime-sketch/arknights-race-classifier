#!/usr/bin/env python3
"""Small manual smoke test for a running API instance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default="student")
    parser.add_argument("--password", default="change-me")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples" / "arknights_canine.png",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=30.0) as client:
        health = client.get("/health")
        print("GET /health", health.status_code, health.json())
        info = client.get("/info")
        print("GET /info", info.status_code, info.json())
        version = client.get("/version")
        print("GET /version", version.status_code, version.json())

        token_response = client.post(
            "/auth/token",
            data={"username": args.username, "password": args.password},
        )
        print("POST /auth/token", token_response.status_code)
        if token_response.status_code != 200:
            print(token_response.text)
            return 1
        tokens = token_response.json()
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}
        print("  refresh_token:", "yes" if tokens.get("refresh_token") else "no")

        classes = client.get("/classes", headers=headers)
        print("GET /classes", classes.status_code, classes.json())

        with args.image.open("rb") as handle:
            image_response = client.post(
                "/predict",
                headers=headers,
                params={"top_k": args.top_k},
                files={"file": (args.image.name, handle, "image/png")},
            )
        print("POST /predict", image_response.status_code)
        print(json.dumps(image_response.json(), ensure_ascii=False, indent=2))

        metrics = client.get("/metrics")
        print(
            "GET /metrics",
            metrics.status_code,
            "prometheus" if "http_requests_total" in metrics.text else "no metrics",
        )

        refreshed = client.post(
            "/auth/refresh",
            json={"refresh_token": tokens["refresh_token"]},
        )
        print("POST /auth/refresh", refreshed.status_code)
        if refreshed.status_code == 200:
            new_headers = {"Authorization": f"Bearer {refreshed.json()['access_token']}"}
            print("POST /auth/logout", client.post("/auth/logout", headers=new_headers).status_code)

        return 0 if info.status_code == 200 and image_response.status_code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
