"""Small REST client used by the Streamlit dashboard."""

import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT_SECONDS = 10


@dataclass
class ApiClientError(Exception):
    """A user-facing error returned while calling the REST API."""

    message: str
    status_code: int | None = None

    def __str__(self) -> str:
        return self.message


def _get(
    path: str,
    *,
    api_base_url: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"{api_base_url.rstrip('/')}{path}"

    if params:
        url = f"{url}?{urlencode(params)}"

    request = Request(
        url,
        headers={"Accept": "application/json"},
    )

    try:
        with urlopen(
            request,
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = _error_detail(error)
        raise ApiClientError(
            message=detail,
            status_code=error.code,
        ) from error
    except URLError as error:
        raise ApiClientError(
            message=(
                "Could not connect to the Market Intelligence API. "
                "Start FastAPI and confirm the API base URL."
            )
        ) from error


def _error_detail(error: HTTPError) -> str:
    try:
        response = json.loads(error.read().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return f"The API returned HTTP {error.code}."

    detail = response.get("detail")

    if isinstance(detail, str):
        return detail

    return f"The API returned HTTP {error.code}."


def get_stocks(api_base_url: str) -> list[str]:
    response = _get("/stocks", api_base_url=api_base_url)
    return response["stocks"]


def get_recommendations(
    api_base_url: str,
) -> list[dict[str, Any]]:
    response = _get(
        "/recommendations",
        api_base_url=api_base_url,
    )
    return response["data"]


def get_market_data(
    ticker: str,
    *,
    api_base_url: str,
    limit: int = 100,
) -> list[dict[str, Any]]:
    response = _get(
        f"/market/{ticker}",
        api_base_url=api_base_url,
        params={"limit": limit},
    )
    return response["data"]


def get_recommendation(
    ticker: str,
    *,
    api_base_url: str,
) -> dict[str, Any]:
    return _get(
        f"/recommendations/{ticker}",
        api_base_url=api_base_url,
    )


def get_explanation(
    ticker: str,
    *,
    api_base_url: str,
    top_k: int = 10,
) -> dict[str, Any]:
    return _get(
        f"/recommendations/{ticker}/explanation",
        api_base_url=api_base_url,
        params={"top_k": top_k},
    )
