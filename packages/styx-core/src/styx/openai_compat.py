"""Shared HTTP conventions for OpenAI-compatible inference servers."""

from urllib.parse import urlsplit

import httpx


def api_base_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if (
        parsed.scheme not in {"http", "https"} or not parsed.hostname
        or parsed.username is not None or parsed.query or parsed.fragment
    ):
        raise ValueError("Expected an HTTP inference base URL without credentials or parameters")
    return base_url.rstrip("/")


def bearer_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def ping_models(base_url: str, api_key: str | None) -> bool:
    try:
        response = httpx.get(
            f"{api_base_url(base_url)}/models",
            headers=bearer_headers(api_key), timeout=2.0,
        )
        return response.is_success
    except (httpx.HTTPError, ValueError):
        return False
