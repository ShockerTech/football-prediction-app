"""Tiny Supabase PostgREST client over HTTPS (port 443).

Hugging Face Spaces only allow outbound traffic on ports 80, 443 and 8080, so the Space cannot
open a Postgres connection (5432/6543). It reads through Supabase's REST API instead.
"""
from __future__ import annotations

from typing import Any


def build_headers(key: str) -> dict[str, str]:
    """New-style keys (sb_secret_..., sb_publishable_...) go in `apikey` only; Supabase rejects them
    in `Authorization`. Legacy JWT keys (eyJ...) are also sent as the bearer token."""
    headers = {"apikey": key, "Content-Type": "application/json"}
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    return headers


class SupabaseRest:
    def __init__(self, url: str, key: str, timeout: float = 20.0) -> None:
        import httpx

        self._client = httpx.AsyncClient(
            base_url=url.rstrip("/") + "/rest/v1", headers=build_headers(key), timeout=timeout)

    async def rpc(self, fn: str, params: dict[str, Any]) -> Any:
        resp = await self._client.post(f"/rpc/{fn}", json=params)
        resp.raise_for_status()
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()
