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

PIPELINE_MODES = ("auto", "manual")

_PIPELINE_KEYWORDS = [
    "generate a video", "create a video", "make a video",
    "generate video", "create video", "make video",
    "video of", "scene of", "sequence of",
    "animate a scene", "generate a scene",
]

KLING_CLIP_DURATIONS = [5, 10]
DEFAULT_VIDEO_DURATION = 30
MAX_PIPELINE_SCENES = 20

_EXPLICIT_SCENE_PATTERN = re.compile(
    r"\bSCENE\s*\d+\b", re.IGNORECASE
)


def count_explicit_scenes(user_input: str) -> int:
    """Count how many explicitly numbered scenes the user described (e.g. SCENE 1, SCENE 2)."""
    matches = _EXPLICIT_SCENE_PATTERN.findall(user_input)
    unique = {m.upper() for m in matches}
    return len(unique)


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


def compute_pipeline_params(target_duration_sec: int, explicit_scenes: int = 0) -> dict:
    """
    Find the best (clip_duration, num_clips) combination to match the target
    video duration.  Kling only supports 5 s and 10 s clips.

    Scoring (lower is better):
      1. Duration gap  — |actual_total − target| should be minimal.
      2. Scene penalty  — when the user explicitly defined N scenes, we must
         never produce fewer clips than N (that would merge scenes).  Clean
         multiples of N are preferred so the LLM can evenly split shots.
      3. Prefer longer clips (fewer API calls) as a tiebreaker.
    """
    candidates = []
    for clip_dur in KLING_CLIP_DURATIONS:
        num_clips = max(1, round(target_duration_sec / clip_dur))
        num_clips = min(num_clips, MAX_PIPELINE_SCENES)
        total = num_clips * clip_dur
        diff = abs(total - target_duration_sec)

        if explicit_scenes > 0:
            if num_clips < explicit_scenes:
                penalty = 100 + (explicit_scenes - num_clips)
            elif num_clips % explicit_scenes == 0:
                penalty = 0
            else:
                penalty = num_clips % explicit_scenes
        else:
            penalty = 0

        # Tiebreaker: prefer 10 s (fewer images, fewer API calls)
        candidates.append((diff, penalty, -clip_dur, clip_dur, num_clips, total))

    candidates.sort()
    _, _, _, clip_dur, num_clips, estimated_total = candidates[0]

    return {
        "clip_duration": str(clip_dur),
        "num_clips": num_clips,
        "target_duration": target_duration_sec,
        "estimated_total": estimated_total,
        "scenes_from_user": explicit_scenes > 0,
        "user_scene_count": explicit_scenes,
    }


def _build_decompose_prompt(
    num_clips: int,
    target_duration: int,
    clip_duration: int,
    scenes_from_user: bool,
    user_scene_count: int,
) -> str:
    """Build a dynamic system prompt for the scene decomposition LLM."""
    if scenes_from_user:
        shots_per_scene = num_clips // user_scene_count
        leftover = num_clips % user_scene_count
        if shots_per_scene == 1 and leftover == 0:
            scene_count_instruction = (
                f"- The user has explicitly described {user_scene_count} scenes.\n"
                f"- You MUST produce EXACTLY {num_clips} image prompts — one per scene.\n"
                "- Do NOT merge, skip, or reduce any scene.\n"
            )
        else:
            scene_count_instruction = (
                f"- The user has explicitly described {user_scene_count} narrative scenes.\n"
                f"- To reach ~{target_duration}s at {clip_duration}s per clip, we need "
                f"{num_clips} image prompts total.\n"
                f"- Expand each narrative scene into {shots_per_scene}"
                + (f"–{shots_per_scene + 1}" if leftover else "")
                + " visual shots (different camera angles, moments, or actions "
                "within that scene).\n"
                "- Do NOT skip or merge any of the user's scenes.\n"
            )
        scene_count_instruction += (
            f"- Each clip will be {clip_duration} seconds long "
            f"(total ≈ {num_clips * clip_duration}s).\n"
        )
    else:
        scene_count_instruction = (
            f"- The target video is approximately {target_duration} seconds long.\n"
            f"- Generate exactly {num_clips} image prompts "
            f"({clip_duration}s per clip = {num_clips * clip_duration}s total).\n"
            "- If the script describes distinct narrative moments, create one prompt "
            "per moment. Otherwise, break the narrative into logical visual beats.\n"
        )

    return (
        "You are a scene decomposition assistant for cinematic video generation.\n"
        "When given a video generation request, respond ONLY with a JSON object — "
        "no prose, no explanation, no markdown fences.\n"
        'Format: {"mode": "pipeline", "scenes": [{"id": 1, "prompt": "..."}, ...]}\n'
        "\n"
        "Guidelines:\n"
        + scene_count_instruction +
        "- Each prompt describes what the camera sees for that shot.\n"
        "- Reference characters by name or role (e.g. 'the girl', 'the ghost', "
        "'the baby') but do NOT describe their physical appearance, clothing, "
        "hair, or facial features — character visuals are defined in a separate "
        "spec and prepended automatically. Repeating appearance details will "
        "cause conflicts and inconsistency.\n"
        "- Focus ONLY on: action, pose, expression, spatial arrangement between "
        "characters, environment/setting details, lighting, camera angle, and mood.\n"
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
    Parse the user's requested duration, detect explicit scene definitions,
    compute optimal clip count and clip duration, then ask Qwen to decompose
    the request into visual scene/shot prompts.

    Priority:
      1. If the user explicitly numbered scenes (SCENE 1, SCENE 2 …), honour
         that count and compute how many clips are needed to fill the duration.
         Scenes may be expanded into multiple shots.
      2. Otherwise, compute clip count purely from the requested duration.

    Returns parsed dict with keys:
      mode, scenes, clip_duration, target_duration, estimated_total
    """
    raw_duration = parse_video_duration(user_input)
    target_sec = raw_duration if raw_duration else DEFAULT_VIDEO_DURATION

    explicit = count_explicit_scenes(user_input)
    params = compute_pipeline_params(target_sec, explicit_scenes=explicit)
    clip_dur = int(params["clip_duration"])
    system_prompt = _build_decompose_prompt(
        num_clips=params["num_clips"],
        target_duration=target_sec,
        clip_duration=clip_dur,
        scenes_from_user=params["scenes_from_user"],
        user_scene_count=params.get("user_scene_count", 0),
    )

    print(f"[Pipeline] Duration requested: {raw_duration}s (using {target_sec}s)")
    print(f"[Pipeline] Explicit user scenes detected: {explicit}")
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

    actual_count = len(plan.get("scenes", []))
    plan["clip_duration"] = params["clip_duration"]
    plan["target_duration"] = params["target_duration"]
    plan["estimated_total"] = actual_count * clip_dur

    return plan


_CHARACTER_SPEC_SYSTEM = (
    "You are a character consistency assistant for cinematic AI video production.\n"
    "Given a user's video script and scene prompts, produce a STRUCTURED CHARACTER "
    "REFERENCE BLOCK using the exact format below. This block will be prepended to "
    "every image-generation prompt so ALL generated images look visually identical.\n\n"
    "You MUST output EXACTLY these labeled sections (no other text, no JSON, no markdown):\n\n"
    "APPEARANCE: [Age, gender, ethnicity/skin tone with specific shade, exact height/build. "
    "Be precise — e.g. 'medium-brown skin' not 'dark skin'.]\n"
    "FACE: [Face shape, eye color, eyebrow style, nose shape, lip shape, jaw shape, "
    "facial hair status — e.g. 'clean-shaven, no beard, no mustache'.]\n"
    "HAIR: [Exact hair color, length, texture, style — e.g. 'short curly jet-black hair, "
    "close-cropped on sides, slightly longer on top'.]\n"
    "CLOTHING: [EXACT garments with specific colors — e.g. 'black sleeveless tank top, "
    "navy blue fitted jeans, dark gray running shoes with white soles'. "
    "Also state what they are NOT wearing — e.g. 'No jacket, no coat, no hat, no watch, "
    "no jewelry, no backpack, no gloves'.]\n"
    "STYLE: [Art/rendering style, lighting, color palette — e.g. '3D Pixar-style animation, "
    "warm golden-hour lighting, soft shadows, vibrant saturated colors'.]\n"
    "NEGATIVE: [Things the image model must AVOID — clothing variations, accessory changes, "
    "style drift. e.g. 'different clothing, wardrobe change, jacket, coat, long sleeves, "
    "hoodie, hat, glasses, facial hair, beard, different hair color, extra accessories, "
    "photorealistic, live-action'. Always include 'different clothing, wardrobe change'.]\n\n"
    "Rules:\n"
    "- Be exhaustively specific. Vague descriptions like 'casual clothes' cause the image "
    "model to generate different outfits each time.\n"
    "- The CLOTHING section must list every visible garment and explicitly exclude alternatives.\n"
    "- The NEGATIVE section is mandatory and must contain at least 8 exclusion terms.\n"
    "- If the script has no identifiable characters (e.g. nature montage), output STYLE and "
    "NEGATIVE sections only.\n"
    "- Keep each section to 1–3 sentences. Total output under 200 words."
)


def build_character_consistency_spec(user_input: str, scenes: list) -> str:
    """Ask Qwen to generate a reusable character / style reference block."""
    scene_list = "\n".join(
        f"  Scene {s['id']}: {s['prompt']}" for s in scenes
    )
    user_content = (
        f"USER SCRIPT:\n{user_input}\n\n"
        f"SCENE PROMPTS:\n{scene_list}"
    )
    messages = [
        {"role": "system", "content": _CHARACTER_SPEC_SYSTEM},
        {"role": "user", "content": user_content},
    ]
    response = run_qwen_inference(messages, [])
    spec = (response.get("text") or "").strip()
    spec = spec.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    print(f"[Pipeline] Character spec ({len(spec)} chars): {spec[:120]}...")
    return spec


_QA_CHECK_SYSTEM = (
    "You are a QA reviewer for an AI video pipeline. You are given a character "
    "consistency reference and a list of scene prompts with their generation status. "
    "For each scene that was generated successfully, decide if its prompt is well-aligned "
    "with the character reference. If a prompt is missing key character details or "
    "contradicts the reference, mark it for regeneration.\n\n"
    "Respond ONLY with a JSON array of scene IDs that should be regenerated. "
    "If all scenes look good, respond with an empty array: []\n"
    "No prose, no explanation, no markdown fences — just the JSON array."
)


def qa_check_scenes(character_spec: str, scenes: list) -> list[int]:
    """Return list of scene IDs that need regeneration based on prompt alignment."""
    scene_list = "\n".join(
        f"  Scene {s['id']} [{s.get('status','?')}]: {s['prompt']}"
        for s in scenes
    )
    user_content = (
        f"CHARACTER REFERENCE:\n{character_spec}\n\n"
        f"SCENES:\n{scene_list}"
    )
    messages = [
        {"role": "system", "content": _QA_CHECK_SYSTEM},
        {"role": "user", "content": user_content},
    ]
    response = run_qwen_inference(messages, [])
    raw = (response.get("text") or "").strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        ids = json.loads(raw)
        if isinstance(ids, list):
            return [int(i) for i in ids]
    except (json.JSONDecodeError, ValueError):
        pass
    return []


_CLIP_PROMPT_REFINE_SYSTEM = (
    "You are a video prompt engineer for the Kling AI model. "
    "You will receive an original video scene prompt and a user instruction describing what to change. "
    "Merge them into a single, clean, complete video generation prompt.\n\n"
    "Rules:\n"
    "- Incorporate the user's instruction naturally into the original prompt\n"
    "- Keep the core scene intent, setting, and characters from the original\n"
    "- Output ONLY the final merged prompt — no explanation, no preamble, no quotes\n"
    "- Write a single descriptive paragraph ready to send directly to Kling"
)


def refine_clip_prompt(original_prompt: str, instruction: str) -> str:
    """
    Merge an original scene prompt with a user instruction into one refined
    Kling-ready video generation prompt.  Returns original_prompt unchanged
    if the LLM returns an empty response.
    """
    user_content = (
        f"ORIGINAL SCENE PROMPT:\n{original_prompt}\n\n"
        f"USER INSTRUCTION:\n{instruction}"
    )
    messages = [
        {"role": "system", "content": _CLIP_PROMPT_REFINE_SYSTEM},
        {"role": "user", "content": user_content},
    ]
    response = run_qwen_inference(messages, [])
    refined = (response.get("text") or "").strip()
    refined = refined.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if not refined:
        return original_prompt
    print(f"[Pipeline] Refined clip prompt ({len(refined)} chars): {refined[:120]}...")
    return refined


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

            # Load prior conversation turns for context (memory)
            prior_history = session_manager.get_history(session_id)
            history_messages = [
                {"role": msg["role"], "content": msg["content"]}
                for msg in prior_history
                if msg["role"] in ("user", "assistant") and msg.get("content")
            ]

            messages = [
                {"role": "system", "content": system_content},
                *history_messages,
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

