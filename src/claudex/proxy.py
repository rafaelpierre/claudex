"""
Reverse proxy for Claude Code → OpenRouter.

Claude Code speaks Anthropic /v1/messages format.
OpenRouter expects OpenAI /chat/completions format.

This proxy translates between the two on the fly, including streaming SSE.
"""

import os
import re
import logging
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, urlencode

import orjson
from dotenv import load_dotenv

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, Response

from .translation import anthropic_to_openai, openai_to_anthropic_response
from .streaming import translate_stream

logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
# Suppress noisy httpx/httpcore internals (e.g. GeneratorExit on stream close)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

load_dotenv()

BASE_URL = os.environ.get("BASE_URL", "").rstrip("/")
if not BASE_URL:
    raise RuntimeError("BASE_URL environment variable is required")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY environment variable is required")

TARGET_MODEL = os.environ.get("TARGET_MODEL", "anthropic/claude-sonnet-4.6")

TIMEOUT = httpx.Timeout(
    connect=10.0,
    read=float(os.environ.get("READ_TIMEOUT", "300")),
    write=60.0,
    pool=10.0,
)

HOP_BY_HOP = frozenset([
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
])

ANTHROPIC_ONLY_HEADERS = frozenset([
    "anthropic-version", "anthropic-beta", "x-api-key",
])

logger = logging.getLogger(__name__)

# Shared async HTTP client — lives for the lifetime of the app.
# Using a single client enables connection pooling across all requests.
_http_client: httpx.AsyncClient


HTTP2 = os.environ.get("HTTP2", "").lower() in ("1", "true", "yes")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _http_client
    _http_client = httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True, http2=HTTP2)
    logger.info("Starting proxy → %s (model: %s, http2=%s)", BASE_URL, TARGET_MODEL, HTTP2)
    yield
    await _http_client.aclose()


app = FastAPI(lifespan=lifespan)


# ---------------------------------------------------------------------------
# Header helpers
# ---------------------------------------------------------------------------

def _strip_hop_by_hop(headers: dict) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


def _upstream_headers(request_headers: dict) -> dict:
    """Build headers for an OpenRouter upstream request."""
    headers = {
        k: v for k, v in request_headers.items()
        if k.lower() not in HOP_BY_HOP and k.lower() not in ANTHROPIC_ONLY_HEADERS
    }
    headers["host"] = httpx.URL(BASE_URL).host
    headers["authorization"] = f"Bearer {OPENROUTER_API_KEY}"
    headers["content-type"] = "application/json"
    return headers


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def proxy(request: Request, path: str):
    body = await request.body()

    if path in ("v1/messages", "v1/messages/") and request.method == "POST":
        return await _handle_messages(request, body)

    return await _passthrough(request, path, body)


async def _handle_messages(request: Request, body: bytes) -> Response:
    try:
        anthropic_body = orjson.loads(body)
    except orjson.JSONDecodeError:
        return _error_response(400, "invalid JSON")

    original_model = anthropic_body.get("model", TARGET_MODEL)
    is_stream = anthropic_body.get("stream", False)

    oai_body = anthropic_to_openai(anthropic_body, TARGET_MODEL)
    oai_bytes = orjson.dumps(oai_body)

    if logger.isEnabledFor(logging.DEBUG):
        msgs = oai_body.get("messages", [])
        sys_msg = next((m for m in msgs if m.get("role") == "system"), None)
        sys_chars = len(sys_msg["content"]) if sys_msg else 0
        # Scan system prompt for the working directory
        working_dir = "<not found>"
        if sys_msg:
            sys_text = sys_msg["content"]
            for pattern in (
                r"<working_directory>(.*?)</working_directory>",
                r"<cwd>(.*?)</cwd>",
                r"working[_ ]directory[\"']?\s*[:=]\s*[\"']?([^\s\"'<\n]+)",
                r"(?:current[_ ])?directory[:\s]+([/~][^\s\n]+)",
            ):
                m = re.search(pattern, sys_text, re.IGNORECASE)
                if m:
                    working_dir = m.group(1)
                    break
            else:
                # Couldn't find it — dump a snippet to help locate it
                snippet = sys_text[:500].replace("\n", "\\n")
                logger.debug("System prompt snippet: %s", snippet)
        logger.debug(
            "Outgoing OAI: model=%s messages=%d system_chars=%d working_directory=%s",
            oai_body.get("model"), len(msgs), sys_chars, working_dir,
        )

    headers = _upstream_headers(dict(request.headers))
    headers["content-length"] = str(len(oai_bytes))

    upstream_url = f"{BASE_URL}/chat/completions"
    logger.info("POST /v1/messages → %s (stream=%s, model=%s)", upstream_url, is_stream, oai_body.get("model"))

    upstream = await _http_client.send(
        httpx.Request(method="POST", url=upstream_url, headers=headers, content=oai_bytes),
        stream=True,
    )

    if upstream.status_code >= 400:
        error_body = await upstream.aread()
        await upstream.aclose()
        logger.error("Upstream error %s: %s", upstream.status_code, error_body.decode(errors="replace"))
        return Response(content=error_body, status_code=upstream.status_code,
                        media_type="application/json")

    if is_stream:
        return StreamingResponse(
            translate_stream(upstream, original_model),
            status_code=200,
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    raw = await upstream.aread()
    await upstream.aclose()

    if not raw or not raw.strip():
        logger.error("Upstream returned empty body with status %s", upstream.status_code)
        return _error_response(502, "Upstream returned empty response")

    try:
        oai_response = orjson.loads(raw)
    except orjson.JSONDecodeError:
        logger.error("Upstream returned invalid JSON (status %s): %r", upstream.status_code, raw[:200])
        return _error_response(502, "Upstream returned invalid JSON")

    return Response(
        content=orjson.dumps(openai_to_anthropic_response(oai_response, original_model)),
        status_code=200,
        media_type="application/json",
    )


async def _passthrough(request: Request, path: str, body: bytes) -> Response:
    """Forward any non-messages request to the upstream as-is."""
    url = f"{BASE_URL}/{path}"
    if request.url.query:
        _STRIP_PARAMS = {"beta"}
        qs = {k: v for k, v in parse_qs(request.url.query, keep_blank_values=True).items()
              if k not in _STRIP_PARAMS}
        if qs:
            url = f"{url}?{urlencode(qs, doseq=True)}"

    headers = _strip_hop_by_hop(dict(request.headers))
    headers["host"] = httpx.URL(BASE_URL).host
    headers["authorization"] = f"Bearer {OPENROUTER_API_KEY}"

    if body and headers.get("content-type", "").startswith("application/json"):
        try:
            payload = orjson.loads(body)
            if "model" in payload:
                payload["model"] = TARGET_MODEL
                body = orjson.dumps(payload)
                headers["content-length"] = str(len(body))
        except (orjson.JSONDecodeError, KeyError):
            pass

    logger.info("%s %s", request.method, url)

    upstream = await _http_client.send(
        httpx.Request(method=request.method, url=url, headers=headers, content=body),
        stream=True,
    )

    response_headers = _strip_hop_by_hop(dict(upstream.headers))
    content_type = upstream.headers.get("content-type", "")
    is_streaming = (
        "text/event-stream" in content_type
        or upstream.headers.get("transfer-encoding", "").lower() == "chunked"
    )

    logger.info("← %s %s (streaming=%s)", upstream.status_code, url, is_streaming)

    if upstream.status_code >= 400:
        error_body = await upstream.aread()
        await upstream.aclose()
        logger.error("Upstream error %s %s: %s", upstream.status_code, url,
                     error_body.decode(errors="replace"))
        return Response(content=error_body, status_code=upstream.status_code,
                        headers=response_headers, media_type=content_type or None)

    if is_streaming:
        async def stream_body():
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(stream_body(), status_code=upstream.status_code,
                                 headers=response_headers, media_type=content_type or None)

    content = await upstream.aread()
    await upstream.aclose()
    return Response(content=content, status_code=upstream.status_code,
                    headers=response_headers, media_type=content_type or None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _error_response(status_code: int, message: str) -> Response:
    return Response(
        content=orjson.dumps({"type": "error", "error": {"type": "api_error", "message": message}}),
        status_code=status_code,
        media_type="application/json",
    )


