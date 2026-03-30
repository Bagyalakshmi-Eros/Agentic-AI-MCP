from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Optional

from mcp import ClientSession
from mcp.client.sse import sse_client

from modules.config import KLING_DEFAULT_DURATION, MCP_SERVER_URL, SYSTEM_PROMPT
from modules.inference import get_reasoning_components, run_qwen_inference
from modules.memory import long_term_memory, session_manager
from modules.planner import max_iterations
from modules.tools import AUDIO_TOOLS, IMAGE_TOOLS, VIDEO_TOOLS, mcp_tools_to_qwen_schema

# ── Pipeline intent detection & scene decomposition ───────────────────────────

_PIPELINE_KEYWORDS = [
    "generate a video", "create a video", "make a video",
    "generate video", "create video", "make video",
    "video of", "scene of", "sequence of",
    "animate a scene", "generate a scene",
]

KLING_CLIP_DURATIONS = [5, 10]
DEFAULT_VIDEO_DURATION = 30
MAX_PIPELINE_SCENES = 20

_DURATION_PATTERNS = [
    (re.compile(
        r"~?\s*(?:about|around|approximately|roughly)?\s*"
        r"(\d+(?:\.\d+)?)\s*(?:minutes?|mins?)\b", re.IGNORECASE), "min"),
    (re.compile(
        r"~?\s*(?:about|around|approximately|roughly)?\s*"
        r"(\d+(?:\.\d+)?)\s*(?:seconds?|secs?)\b", re.IGNORECASE), "sec"),
    (re.compile(r"(\d+):(\d{2})\s*(?:min|duration|long)?", re.IGNORECASE), "minsec"),
    (re.compile(
        r"~?\s*(?:about|around|approximately|roughly)?\s*"
        r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)\b", re.IGNORECASE), "hr"),
]


def parse_video_duration(user_input: str) -> Optional[int]:
    """
    Extract the requested video duration in seconds from the user's prompt.
    Returns None if no duration is found.
    Handles: "~1 minute", "30 seconds", "2 min", "1:30", "about 90 secs", etc.
    """
    for pattern, unit in _DURATION_PATTERNS:
        match = pattern.search(user_input)
        if match:
            if unit == "minsec":
                return int(match.group(1)) * 60 + int(match.group(2))
            val = float(match.group(1))
            if unit == "min":
                return max(5, int(val * 60))
            elif unit == "sec":
                return max(5, int(val))
            elif unit == "hr":
                return max(5, int(val * 3600))
    return None


def compute_pipeline_params(target_duration_sec: int) -> dict:
    """
    Given a target total video duration, compute the optimal Kling clip duration
    and number of scenes needed.
    """
    if target_duration_sec <= 15:
        clip_dur = 5
    else:
        clip_dur = 10

    num_scenes = max(1, round(target_duration_sec / clip_dur))
    num_scenes = min(num_scenes, MAX_PIPELINE_SCENES)

    estimated_total = num_scenes * clip_dur

    return {
        "clip_duration": str(clip_dur),
        "num_scenes": num_scenes,
        "target_duration": target_duration_sec,
        "estimated_total": estimated_total,
    }


def _build_decompose_prompt(num_scenes: int, target_duration: int) -> str:
    """Build a dynamic system prompt for the scene decomposition LLM."""
    return (
        "You are a scene decomposition assistant for cinematic video generation.\n"
        "When given a video generation request, respond ONLY with a JSON object — "
        "no prose, no explanation, no markdown fences.\n"
        'Format: {"mode": "pipeline", "scenes": [{"id": 1, "prompt": "..."}, ...]}\n'
        "\n"
        "Guidelines:\n"
        f"- The target video is approximately {target_duration} seconds long.\n"
        f"- Generate approximately {num_scenes} scene prompts to cover the full duration.\n"
        "- If the user's script explicitly describes scenes, break each narrative scene "
        "into multiple visual shots when it contains distinct actions, camera angles, "
        "or moments. For example, a scene describing a character walking, then climbing, "
        "then sitting down could become 2-3 separate shots.\n"
        "- Each prompt must be a detailed, cinematic, self-contained image description "
        "suitable for AI image generation — describe what the camera sees.\n"
        "- Focus on visual composition: subject, environment, lighting, camera angle, "
        "mood, and color palette.\n"
        "- Do NOT include dialogue or voiceover text in the prompts.\n"
        "- Prompts should flow logically to form a coherent visual narrative.\n"
        "- Do NOT call any tool. Return only valid JSON."
    )


def is_pipeline_intent(user_input: str) -> bool:
    """Return True if the user wants a multi-scene video generated from scratch."""
    lower = user_input.lower()
    return any(kw in lower for kw in _PIPELINE_KEYWORDS)


def decompose_into_scenes(user_input: str) -> dict:
    """
    Parse the user's requested duration, compute optimal scene count and clip
    duration, then ask Qwen to decompose the request into visual scene prompts.

    Returns parsed dict with keys:
      mode, scenes, clip_duration, target_duration, estimated_total
    """
    raw_duration = parse_video_duration(user_input)
    target_sec = raw_duration if raw_duration else DEFAULT_VIDEO_DURATION

    params = compute_pipeline_params(target_sec)
    system_prompt = _build_decompose_prompt(params["num_scenes"], target_sec)

    print(f"[Pipeline] Duration requested: {raw_duration}s (using {target_sec}s)")
    print(f"[Pipeline] Params: {params}")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]
    response = run_qwen_inference(messages, [])
    raw = (response.get("text") or "").strip()

    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    plan = json.loads(raw)

    plan["clip_duration"] = params["clip_duration"]
    plan["target_duration"] = params["target_duration"]
    plan["estimated_total"] = params["estimated_total"]

    return plan

# ─────────────────────────────────────────────────────────────────────────────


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

