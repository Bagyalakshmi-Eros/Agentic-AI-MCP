from __future__ import annotations

import json
import re


# Tools that require image_path (user upload or output from a previous tool)
IMAGE_TOOLS = {"colorize_image", "make_grayscale", "change_background"}
# Tools that require image_path but produce video output
VIDEO_TOOLS = {"image_to_video"}
# Tools that require audio path (user upload or output from a previous tool)
AUDIO_TOOLS = {"voice_clone", "voice_remix_rafi"}
# Face swap tools need source_image_path and target_image_path (two images)
FACE_SWAP_TOOLS = {"face_swap_detect", "face_swap_execute"}


def mcp_tools_to_qwen_schema(mcp_tools: list) -> list:
    qwen_tools = []
    for tool in mcp_tools:
        schema = tool.inputSchema if hasattr(tool, "inputSchema") else {}
        qwen_tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": schema,
                },
            }
        )
    return qwen_tools


def parse_qwen_response(raw: str) -> dict:
    raw_stripped = (raw or "").strip()

    if "<tool_call>" in raw_stripped:
        tool_calls = []
        matches = re.findall(
            r"<tool_call>\s*(.*?)\s*</tool_call>", raw_stripped, re.DOTALL
        )
        for match in matches:
            try:
                parsed = json.loads(match)
                tool_calls.append(
                    {
                        "name": parsed.get("name", ""),
                        "arguments": parsed.get("arguments", parsed.get("parameters", {})),
                    }
                )
            except json.JSONDecodeError:
                continue

        if tool_calls:
            text_only = re.sub(
                r"<tool_call>.*?</tool_call>", "", raw_stripped, flags=re.DOTALL
            )
            text_only = text_only.replace("<|im_end|>", "").strip()
            return {"type": "tool_calls", "text": text_only, "tool_calls": tool_calls}

    # Fallback: tool_name("prompt")
    fallback_tool_calls = []
    for tool_name, arg_name in (("text_to_image", "prompt"),):
        pat = re.compile(
            r"\b"
            + re.escape(tool_name)
            + r"\s*\(\s*[\"']((?:[^\"'\\]|\\.)*)[\"']\s*\)",
            re.IGNORECASE,
        )
        for m in pat.finditer(raw_stripped):
            arg_val = m.group(1).replace('\\"', '"').replace("\\\\", "\\")
            fallback_tool_calls.append(
                {"name": tool_name, "arguments": {arg_name: arg_val}}
            )
    if fallback_tool_calls:
        clean = (
            raw_stripped.replace("<|im_end|>", "")
            .replace("<|endoftext|>", "")
            .strip()
        )
        return {"type": "tool_calls", "text": "", "tool_calls": fallback_tool_calls}

    clean = (
        raw_stripped.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    )
    return {"type": "text", "text": clean, "tool_calls": []}

