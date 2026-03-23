"""
OpenAI SSE → Anthropic SSE stream translation.
"""

import uuid
import logging

import httpx
import orjson

from .translation import _FINISH_REASON_MAP

logger = logging.getLogger(__name__)


def _sse_event(event_type: str, data: dict) -> bytes:
    return b"event: " + event_type.encode() + b"\ndata: " + orjson.dumps(data) + b"\n\n"


async def translate_stream(upstream: httpx.Response, original_model: str):
    """Consume an OpenAI SSE response and yield Anthropic SSE events."""
    msg_id = f"msg_{uuid.uuid4().hex}"
    input_tokens = 0
    output_tokens = 0
    sent_message_start = False
    sent_content_block_start = False
    sent_thinking_block = False
    finish_reason = None
    tool_calls_acc: dict[int, dict] = {}
    block_index = 0

    try:
        async for line in upstream.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break

            try:
                chunk = orjson.loads(raw)
            except orjson.JSONDecodeError:
                continue

            if chunk.get("usage"):
                u = chunk["usage"]
                input_tokens = u.get("prompt_tokens", input_tokens)
                output_tokens = u.get("completion_tokens", output_tokens)

            choices = chunk.get("choices", [])
            if not choices:
                continue

            choice = choices[0]
            delta = choice.get("delta", {})
            finish_reason = choice.get("finish_reason") or finish_reason

            if not sent_message_start:
                sent_message_start = True
                yield _sse_event("message_start", {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": original_model,
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                    },
                })
                yield _sse_event("ping", {"type": "ping"})

            # Thinking deltas
            for rd in delta.get("reasoning_details") or []:
                if rd.get("type") == "thinking":
                    thinking_text = rd.get("thinking", "")
                    if not sent_thinking_block:
                        sent_thinking_block = True
                        yield _sse_event("content_block_start", {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "thinking", "thinking": ""},
                        })
                    if thinking_text:
                        yield _sse_event("content_block_delta", {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "thinking_delta", "thinking": thinking_text},
                        })

            # Text delta
            text = delta.get("content")
            if text:
                if not sent_content_block_start:
                    sent_content_block_start = True
                    if sent_thinking_block:
                        yield _sse_event("content_block_stop", {
                            "type": "content_block_stop", "index": block_index,
                        })
                        block_index += 1
                    yield _sse_event("content_block_start", {
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": {"type": "text", "text": ""},
                    })
                yield _sse_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": block_index,
                    "delta": {"type": "text_delta", "text": text},
                })
                output_tokens += 1

            # Tool call deltas
            for tc_delta in delta.get("tool_calls") or []:
                idx = tc_delta.get("index", 0)
                if idx not in tool_calls_acc:
                    tool_calls_acc[idx] = {"id": "", "name": "", "arguments": ""}
                    fn = tc_delta.get("function", {})
                    tc_block_index = block_index + 1 + idx if sent_content_block_start else block_index + idx
                    yield _sse_event("content_block_start", {
                        "type": "content_block_start",
                        "index": tc_block_index,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc_delta.get("id", f"toolu_{uuid.uuid4().hex[:24]}"),
                            "name": fn.get("name", ""),
                            "input": {},
                        },
                    })
                    tool_calls_acc[idx]["id"] = tc_delta.get("id", "")
                    tool_calls_acc[idx]["name"] = fn.get("name", "")
                    tool_calls_acc[idx]["block_index"] = tc_block_index

                fn = tc_delta.get("function", {})
                args_chunk = fn.get("arguments", "")
                if args_chunk:
                    tool_calls_acc[idx]["arguments"] += args_chunk
                    yield _sse_event("content_block_delta", {
                        "type": "content_block_delta",
                        "index": tool_calls_acc[idx]["block_index"],
                        "delta": {"type": "input_json_delta", "partial_json": args_chunk},
                    })

    except httpx.ReadError:
        logger.warning("Upstream connection dropped mid-stream")
        await upstream.aclose()
        if sent_message_start:
            # We already started a message — emit an SSE error so the client
            # knows the response is incomplete and retries, rather than acting
            # on truncated content (which causes malformed tool calls, etc.).
            yield _sse_event("error", {
                "type": "error",
                "error": {"type": "api_error", "message": "Upstream connection dropped mid-stream"},
            })
        return

    # Close open content blocks
    if sent_thinking_block and not sent_content_block_start:
        yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": block_index})
    if sent_content_block_start:
        yield _sse_event("content_block_stop", {"type": "content_block_stop", "index": block_index})

    for idx in tool_calls_acc:
        yield _sse_event("content_block_stop", {
            "type": "content_block_stop",
            "index": tool_calls_acc[idx]["block_index"],
        })

    yield _sse_event("message_delta", {
        "type": "message_delta",
        "delta": {
            "stop_reason": _FINISH_REASON_MAP.get(finish_reason or "stop", "end_turn"),
            "stop_sequence": None,
        },
        "usage": {"output_tokens": output_tokens},
    })
    yield _sse_event("message_stop", {"type": "message_stop"})
    await upstream.aclose()
