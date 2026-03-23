"""
Anthropic ↔ OpenAI request/response format translation.
"""

import uuid

import orjson

_FINISH_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "stop_sequence",
}


def _content_to_str(content) -> str:
    """Flatten Anthropic content (str or list of blocks) to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif block.get("type") == "tool_result":
                    parts.append(_content_to_str(block.get("content", "")))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def anthropic_to_openai(body: dict, target_model: str) -> dict:
    """Translate an Anthropic /v1/messages request body to OpenAI /chat/completions."""
    messages = []

    if "system" in body:
        system = body["system"]
        system_text = _content_to_str(system) if isinstance(system, list) else system
        messages.append({"role": "system", "content": system_text})

    for msg in body.get("messages", []):
        role = msg["role"]
        content = msg.get("content", "")

        if isinstance(content, list):
            tool_calls = []
            text_parts = []
            thinking_parts = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_use":
                    tool_calls.append({
                        "id": block.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": orjson.dumps(block.get("input", {})).decode(),
                        },
                    })
                elif btype == "tool_result":
                    messages.append({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id", ""),
                        "content": _content_to_str(block.get("content", "")),
                    })
                elif btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "thinking":
                    thinking_parts.append(block.get("thinking", ""))

            if tool_calls:
                oai_msg: dict = {"role": role, "tool_calls": tool_calls}
                if text_parts:
                    oai_msg["content"] = "".join(text_parts)
                if thinking_parts:
                    oai_msg["reasoning_details"] = [
                        {"type": "thinking", "thinking": t} for t in thinking_parts
                    ]
                messages.append(oai_msg)
            elif text_parts or thinking_parts:
                oai_msg = {"role": role, "content": "".join(text_parts)}
                if thinking_parts:
                    oai_msg["reasoning_details"] = [
                        {"type": "thinking", "thinking": t} for t in thinking_parts
                    ]
                messages.append(oai_msg)
            # tool_result messages were already appended above
        else:
            messages.append({"role": role, "content": content})

    oai: dict = {"model": target_model, "messages": messages}

    for field in ("max_tokens", "temperature", "top_p", "stop", "stream", "n"):
        if field in body:
            oai[field] = body[field]

    if body.get("stream"):
        oai["stream_options"] = {"include_usage": True}

    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "enabled":
        oai_reasoning: dict = {"enabled": True}
        if "budget_tokens" in thinking:
            oai_reasoning["max_tokens"] = thinking["budget_tokens"]
        oai["reasoning"] = oai_reasoning

    if "tools" in body:
        oai["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            }
            for t in body["tools"]
        ]

    if "tool_choice" in body:
        tc = body["tool_choice"]
        if isinstance(tc, dict):
            tc_type = tc.get("type", "auto")
            if tc_type == "any":
                oai["tool_choice"] = "required"
            elif tc_type == "tool":
                oai["tool_choice"] = {"type": "function", "function": {"name": tc.get("name", "")}}
            else:
                oai["tool_choice"] = tc_type
        else:
            oai["tool_choice"] = tc

    return oai


def openai_to_anthropic_response(oai: dict, original_model: str) -> dict:
    """Translate an OpenAI chat completion response to Anthropic messages format."""
    choice = oai.get("choices", [{}])[0]
    message = choice.get("message", {})
    finish_reason = choice.get("finish_reason", "stop")
    usage = oai.get("usage", {})

    content = []

    for rd in message.get("reasoning_details") or []:
        if rd.get("type") == "thinking" and rd.get("thinking"):
            content.append({
                "type": "thinking",
                "thinking": rd["thinking"],
                "signature": rd.get("signature", ""),
            })

    if message.get("content"):
        content.append({"type": "text", "text": message["content"]})

    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            arguments = orjson.loads(fn.get("arguments", "{}"))
        except orjson.JSONDecodeError:
            arguments = {}
        content.append({
            "type": "tool_use",
            "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:24]}"),
            "name": fn.get("name", ""),
            "input": arguments,
        })

    return {
        "id": oai.get("id", f"msg_{uuid.uuid4().hex}"),
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": original_model,
        "stop_reason": _FINISH_REASON_MAP.get(finish_reason, "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }
