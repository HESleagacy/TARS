"""Bounded read-only Phase 9 HTTP client. No shared-database fallback."""

from __future__ import annotations

from typing import Any, Optional
import httpx

from tars.common.security import internal_headers
from ..config import settings


class Phase9ClientError(Exception):
    """Invalid or unsuccessful upstream response."""


class Phase9UnavailableError(Phase9ClientError):
    """Required evaluation service is unavailable."""


class Phase9Client:
    def __init__(self, base_url: Optional[str] = None, timeout: Optional[float] = None) -> None:
        self._base_url = (base_url or settings.PHASE9_API_URL).rstrip("/")
        self._timeout = timeout or settings.LEARNING_CLIENT_TIMEOUT

    async def _get(self, path: str, params: Optional[dict] = None) -> Any:
        try:
            async with httpx.AsyncClient(timeout=self._timeout, headers=internal_headers()) as client:
                response = await client.get(self._base_url + path, params=params)
                response.raise_for_status()
                return response.json()
        except httpx.RequestError:
            raise Phase9UnavailableError("Phase 9 is unreachable") from None
        except (httpx.HTTPStatusError, ValueError):
            raise Phase9ClientError("Phase 9 returned an invalid or unsuccessful response") from None

    async def get_evaluations_by_mission(self, mission_id: str) -> list[dict[str, Any]]:
        data = await self._get(f"/api/v1/evaluations/mission/{mission_id}")
        return data["evaluations"]

    async def get_evaluation(self, evaluation_id: str) -> Optional[dict[str, Any]]:
        return await self._get(f"/api/v1/evaluations/{evaluation_id}")

    async def list_all_evaluations(
        self, mission_ids: Optional[list[str]] = None,
        since: Optional[str] = None, until: Optional[str] = None, limit: int = 100,
    ) -> list[dict[str, Any]]:
        # Page through the same contract with or without mission filters. Filtering
        # never requires access to another phase's tables or lexicographic dates.
        results: list[dict[str, Any]] = []
        offset = 0
        page_size = min(max(limit, 1), 100)
        # Bound scanning as well as output.
        for _ in range(100):
            params: dict[str, Any] = {"limit": page_size, "offset": offset}
            if since:
                params["since"] = since
            if until:
                params["until"] = until
            data = await self._get("/api/v1/evaluations/recent", params)
            page = data.get("evaluations")
            if not isinstance(page, list):
                raise Phase9ClientError("Phase 9 returned an invalid evaluation list")
            results.extend(ev for ev in page if not mission_ids or ev.get("mission_id") in mission_ids)
            if len(results) >= limit or len(page) < page_size:
                return results[:limit]
            offset += len(page)
        raise Phase9ClientError("Evaluation scan exceeded its bounded page budget; narrow the filters")

    async def health_check(self) -> bool:
        try:
            data = await self._get("/health")
            return data.get("postgres") == "ok"
        except Phase9ClientError:
            return False
