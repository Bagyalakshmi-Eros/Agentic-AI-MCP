"""
MCP Agent (Real MCP Client + Qwen Reasoning).

Ported from `Bagya/agent.py` with package imports.
"""

import asyncio
import base64
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

from mcp import ClientSession
from mcp.client.sse import sse_client

from eros_automation.config.settings import (
    MCP_SERVER_URL,
    REASONING_DTYPE,
    REASONING_MODEL_ID,
    SYSTEM_PROMPT,
)
from eros_automation.memory.store import long_term_memory, session_manager


# Tools that require image_path (user upload or output from a previous tool)
IMAGE_TOOLS = {"colorize_image", "make_grayscale", "change_background"}
# Tools that require audio path (user upload or output from a previous tool)
AUDIO_TOOLS = {"voice_clone", "voice_remix_rafi"}


print(f"[Agent] Loading reasoning model: {REASONING_MODEL_ID} ...")

_dtype_map = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_torch_dtype = _dtype_map.get(REASONING_DTYPE, torch.bfloat16)

reasoning_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    REASONING_MODEL_ID,
    torch_dtype=_torch_dtype,
    device_map="auto",
)
reasoning_model.eval()

reasoning_processor = AutoProcessor.from_pretrained(REASONING_MODEL_ID)

print("[Agent] Reasoning model loaded ✅")


def _image_to_base64_str(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _build_vision_message(role: str, text: str, image_path: Optional[str] = None) -> dict:
    if image_path:
        return {
            "role": role,
            "content": [
                {"type": "image", "image": f"file://{os.path.abspath(image_path)}"},
                {"type": "text", "text": text},
            ],
        }
    return {"role": role, "content": text}


def _mcp_tools_to_qwen_schema(mcp_tools: list) -> list:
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


def _run_qwen_inference(messages: list, tools: list) -> dict:
    text_prompt = reasoning_processor.apply_chat_template(
        messages,
        tools=tools if tools else None,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = reasoning_processor(
        text=[text_prompt],
        images=None,
        return_tensors="pt",
    ).to(reasoning_model.device)

    with torch.no_grad():
        output_ids = reasoning_model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )

    new_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    raw_response = reasoning_processor.decode(new_ids, skip_special_tokens=False)
    return _parse_qwen_response(raw_response)


def _parse_qwen_response(raw: str) -> dict:
    raw_stripped = raw.strip()

    if "<tool_call>" in raw_stripped:
        tool_calls = []
        import re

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
    import re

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


async def _run_agent_loop(
    session_id: str,
    user_prompt: str,
    image_path: str,
    audio_path: str,
    user_id: str,
) -> dict:
    output_images = []
    output_audios = []
    tools_called = []

    async with sse_client(MCP_SERVER_URL) as (read, write):
        async with ClientSession(read, write) as mcp_session:
            await mcp_session.initialize()
            print("[Agent] MCP session initialized ✅")

            tools_response = await mcp_session.list_tools()
            mcp_tools = tools_response.tools
            qwen_tools = _mcp_tools_to_qwen_schema(mcp_tools)

            print(f"[Agent] Tools from MCP Server: {[t.name for t in mcp_tools]}")

            memory_context = long_term_memory.get_summary(user_id)
            system_content = SYSTEM_PROMPT
            if memory_context:
                system_content += f"\n\nUser history context: {memory_context}"

            messages = [
                {"role": "system", "content": system_content},
                _build_vision_message("user", user_prompt, image_path),
            ]

            session_manager.add_message(
                session_id=session_id,
                role="user",
                content=user_prompt,
                image_path=image_path,
            )

            current_image = image_path
            current_audio = audio_path
            final_text = ""
            max_iterations = 5

            for iteration in range(max_iterations):
                print(f"\n[Agent] Iteration {iteration + 1} — calling Qwen...")
                response = _run_qwen_inference(messages, qwen_tools)
                print(f"[Agent] Qwen response type: {response['type']}")

                if response["type"] == "tool_calls":
                    messages.append({"role": "assistant", "content": response["text"] or ""})

                    for tc in response["tool_calls"]:
                        tool_name = tc["name"]
                        tool_args = tc["arguments"]

                        print(f"\n[Agent] Executing MCP tool: {tool_name}")
                        print(f"        Arguments: {tool_args}")

                        if tool_name in IMAGE_TOOLS and current_image:
                            tool_args["image_path"] = current_image
                        if tool_name in AUDIO_TOOLS:
                            if tool_name == "voice_clone" and current_audio:
                                tool_args["voice_file_path"] = current_audio
                            elif tool_name == "voice_remix_rafi" and current_audio:
                                tool_args["input_audio_path"] = current_audio

                        mcp_result = await mcp_session.call_tool(
                            name=tool_name,
                            arguments=tool_args,
                        )

                        raw_content = mcp_result.content
                        if raw_content and hasattr(raw_content[0], "text"):
                            result_dict = json.loads(raw_content[0].text)
                        else:
                            result_dict = {"success": False, "error": "Empty MCP response"}

                        print(f"[Agent] Tool result: success={result_dict.get('success')}")

                        tools_called.append(tool_name)

                        session_manager.add_message(
                            session_id=session_id,
                            role="tool_call",
                            content=f"Called {tool_name}",
                            tool_name=tool_name,
                            tool_input=tool_args,
                            tool_result=json.dumps(result_dict),
                        )

                        if result_dict.get("success") and result_dict.get("output_path"):
                            out_path = result_dict["output_path"]
                            if tool_name in AUDIO_TOOLS:
                                current_audio = out_path
                                output_audios.append(out_path)
                            else:
                                current_image = out_path
                                output_images.append(out_path)

                        messages.append(
                            {
                                "role": "tool",
                                "content": json.dumps(result_dict),
                                "name": tool_name,
                            }
                        )
                else:
                    final_text = response["text"]
                    print("[Agent] Final answer received.")
                    break
            else:
                final_text = "I completed the requested edits."

    session_manager.add_message(
        session_id=session_id,
        role="assistant",
        content=final_text,
        image_path=output_images[-1] if output_images else None,
    )

    if tools_called:
        long_term_memory.record(
            user_id=user_id,
            category="past_operations",
            value=f"{', '.join(tools_called)}: {user_prompt[:100]}",
        )

    return {
        "success": bool(output_images or output_audios),
        "response_text": final_text,
        "output_images": output_images,
        "output_audios": output_audios,
        "tools_called": tools_called,
        "session_id": session_id,
    }


class ErosAgent:
    def new_session(self) -> str:
        return session_manager.create_session()

    def get_history(self, session_id: str) -> list:
        return session_manager.get_history(session_id)

    def process(
        self,
        session_id: str,
        user_prompt: str,
        image_path: str = "",
        audio_path: str = "",
        user_id: str = "default_user",
    ) -> dict:
        try:
            return asyncio.run(
                _run_agent_loop(
                    session_id=session_id,
                    user_prompt=user_prompt,
                    image_path=image_path,
                    audio_path=audio_path,
                    user_id=user_id,
                )
            )
        except Exception as e:
            print(f"[Agent] Error: {e}")
            import traceback

            traceback.print_exc()
            return {
                "success": False,
                "response_text": f"❌ Agent error: {str(e)}",
                "output_images": [],
                "output_audios": [],
                "tools_called": [],
            }

