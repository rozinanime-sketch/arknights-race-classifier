"""HTTP API client used by the Streamlit UI (strictly no direct model imports)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True, slots=True)
class APIClientError(Exception):
    """Structured error raised when an HTTP call to the model API fails."""

    status_code: int
    code: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] | None = None

    def __str__(self) -> str:
        prefix = f"[{self.status_code} {self.code}] " if self.status_code else f"[{self.code}] "
        return f"{prefix}{self.message}"


class ArknightsAPIClient:
    """Thin HTTP client around the Arknights Race Classifier FastAPI service."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self._transport,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        token: str | None = None,
        **kwargs: Any,
    ) -> Any:
        headers = dict(kwargs.pop("headers", {}) or {})
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            with self._client() as client:
                response = client.request(method, path, headers=headers, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIClientError(
                0,
                "timeout",
                "Сервер не ответил вовремя. Попробуйте ещё раз.",
            ) from exc
        except httpx.HTTPError as exc:
            raise APIClientError(
                0,
                "connection_error",
                f"Не удалось подключиться к API ({self.base_url}): {exc}",
            ) from exc

        if response.status_code == 204:
            return None

        try:
            payload = response.json()
        except ValueError:
            payload = None

        if response.status_code >= 400:
            if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                err = payload["error"]
                raise APIClientError(
                    status_code=int(err.get("status", response.status_code)),
                    code=str(err.get("code", "api_error")),
                    message=str(err.get("message", response.reason_phrase)),
                    request_id=err.get("request_id"),
                    details=err.get("details") if isinstance(err.get("details"), dict) else None,
                )
            raise APIClientError(
                status_code=response.status_code,
                code="http_error",
                message=response.text[:300] or f"HTTP {response.status_code}",
            )

        return payload

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def info(self) -> dict[str, Any]:
        return self._request("GET", "/info")

    def login(self, username: str, password: str) -> dict[str, Any]:
        if not username.strip() or not password:
            raise APIClientError(400, "empty_credentials", "Введите логин и пароль.")
        return self._request(
            "POST",
            "/auth/token",
            data={"username": username.strip(), "password": password},
        )

    def refresh(self, refresh_token: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/auth/refresh",
            json={"refresh_token": refresh_token},
        )

    def logout(self, access_token: str, refresh_token: str | None = None) -> None:
        payload = {"refresh_token": refresh_token} if refresh_token else {}
        self._request("POST", "/auth/logout", token=access_token, json=payload)

    def me(self, access_token: str) -> dict[str, Any]:
        return self._request("GET", "/auth/me", token=access_token)

    def model_metrics(self, access_token: str) -> dict[str, Any]:
        return self._request("GET", "/model/metrics", token=access_token)

    def predict_image(
        self,
        access_token: str,
        *,
        image_bytes: bytes,
        filename: str,
        content_type: str = "image/png",
        top_k: int = 3,
    ) -> dict[str, Any]:
        if not image_bytes:
            raise APIClientError(400, "empty_input", "Файл не выбран или пустой.")
        return self._request(
            "POST",
            "/predict",
            token=access_token,
            params={"top_k": top_k},
            files={"file": (filename, image_bytes, content_type)},
        )
