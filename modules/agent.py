from __future__ import annotations

import asyncio
import json
import os
from typing import Optional

from mcp import ClientSession
from mcp.client.sse import sse_client

from modules.config import MCP_SERVER_URL, SYSTEM_PROMPT
from modules.inference import get_reasoning_components, run_qwen_inference
from modules.memory import long_term_memory, session_manager
from modules.planner import max_iterations
from modules.tools import AUDIO_TOOLS, IMAGE_TOOLS, VIDEO_TOOLS, mcp_tools_to_qwen_schema


def _build_user_message(user_prompt: str, image_path: str, audio_path: str) -> dict:
    """
    Text-only orchestrator: provide attachment facts explicitly.
    The MCP layer injects actual file paths into tool args at execution time.
    """
    has_image = bool(image_path)
    has_audio = bool(audio_path)

    context_block = (
        "Attachments:\n"
        f"- has_image: {str(has_image).lower()}\n"
        f"- image_path: {os.path.abspath(image_path) if has_image else ''}\n"
        f"- has_audio: {str(has_audio).lower()}\n"
        f"- audio_path: {os.path.abspath(audio_path) if has_audio else ''}\n"
    )
    content = f"{user_prompt.strip()}\n\n{context_block}"
    return {"role": "user", "content": content}


async def _run_agent_loop(
    session_id: str,
    user_prompt: str,
    image_path: str,
    audio_path: str,
    user_id: str,
) -> dict:
    output_images = []
    output_audios = []
    output_videos = []
    tools_called = []

    async with sse_client(MCP_SERVER_URL) as (read, write):
        async with ClientSession(read, write) as mcp_session:
            await mcp_session.initialize()
            print("[Agent] MCP session initialized ✅")

            tools_response = await mcp_session.list_tools()
            mcp_tools = tools_response.tools
            qwen_tools = mcp_tools_to_qwen_schema(mcp_tools)

            print(f"[Agent] Tools from MCP Server: {[t.name for t in mcp_tools]}")

            memory_context = long_term_memory.get_summary(user_id)
            system_content = SYSTEM_PROMPT
            if memory_context:
                system_content += f"\n\nUser history context: {memory_context}"

            messages = [
                {"role": "system", "content": system_content},
                _build_user_message(
                    user_prompt, image_path=image_path, audio_path=audio_path
                ),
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

            for iteration in range(max_iterations()):
                print(f"\n[Agent] Iteration {iteration + 1} — calling Qwen...")
                response = run_qwen_inference(messages, qwen_tools)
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
                        if tool_name in VIDEO_TOOLS and current_image:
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
                            elif tool_name in VIDEO_TOOLS:
                                output_videos.append(out_path)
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
        "success": bool(output_images or output_audios or output_videos),
        "response_text": final_text,
        "output_images": output_images,
        "output_audios": output_audios,
        "output_videos": output_videos,
        "tools_called": tools_called,
        "session_id": session_id,
    }


class ErosAgent:
    def new_session(self) -> str:
        return session_manager.create_session()

    def get_history(self, session_id: str) -> list:
        return session_manager.get_history(session_id)

    def warmup(self) -> None:
        get_reasoning_components()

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
                "output_videos": [],
                "tools_called": [],
            }

