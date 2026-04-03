"""
Agentic Video Pipeline — phase controllers.

Flow:
  start_pipeline()           → create initial state in DB
  run_text_to_image_phase()  → call text_to_image MCP tool per scene (parallel)
  run_image_to_video_phase() → call image_to_video MCP tool per approved scene (parallel)
  merge_clips()              → ffmpeg concat → final video
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import uuid
from datetime import datetime

from mcp import ClientSession
from mcp.client.sse import sse_client

from modules.config import KLING_DEFAULT_DURATION, MCP_SERVER_URL, RESOLUTION_MAP
from modules.paths import OUTPUT_DIR
from modules.pipeline_memory import (
    load_state,
    persist_completed_pipeline,
    save_state,
    update_pipeline_status,
    update_scene,
)


def generate_pipeline_id() -> str:
    return uuid.uuid4().hex[:12]


async def start_pipeline(
    original_prompt: str,
    scene_plan: dict,
    pipeline_id: str,
    user_id: str = "default_user",
    clip_duration: str = "",
    mode: str = "manual",
    character_spec: str = "",
    aspect_ratio: str = "16:9",
) -> dict:
    """Create initial pipeline state and persist to DB."""
    state = {
        "pipeline_id": pipeline_id,
        "user_id": user_id,
        "original_prompt": original_prompt,
        "status": "pending",
        "mode": mode,
        "character_spec": character_spec,
        "aspect_ratio": aspect_ratio,
        "pipeline_seed": random.randint(0, 2**31),
        "clip_duration": clip_duration or KLING_DEFAULT_DURATION,
        "created_at": datetime.utcnow().isoformat(),
        "updated_at": datetime.utcnow().isoformat(),
        "scenes": [
            {
                "id": s["id"],
                "prompt": s["prompt"],
                "image_path": None,
                "clip_path": None,
                "status": "pending",
                "error": None,
            }
            for s in scene_plan.get("scenes", [])
        ],
    }
    await save_state(pipeline_id, state)
    return state


async def _call_mcp_tool(tool_name: str, arguments: dict) -> dict:
    """Open a fresh MCP connection, call one tool, return result dict."""
    async with sse_client(MCP_SERVER_URL) as (read, write):
        async with ClientSession(read, write) as mcp_session:
            await mcp_session.initialize()
            result = await mcp_session.call_tool(name=tool_name, arguments=arguments)
            raw = result.content
            if raw and hasattr(raw[0], "text"):
                return json.loads(raw[0].text)
            return {"success": False, "error": "Empty MCP response"}


_NEGATIVE_RE = re.compile(r"^NEGATIVE:\s*(.+)", re.MULTILINE | re.IGNORECASE)

MAX_NEGATIVE_TERMS = 30


def _dedup_and_cap(csv_text: str, limit: int = MAX_NEGATIVE_TERMS) -> str:
    """Deduplicate comma-separated terms and enforce a hard count cap."""
    terms = [t.strip() for t in csv_text.split(",") if t.strip()]
    seen: set[str] = set()
    unique: list[str] = []
    for t in terms:
        key = t.lower()
        if key not in seen:
            seen.add(key)
            unique.append(t)
    return ", ".join(unique[:limit])


def parse_character_spec(character_spec: str) -> tuple[str, str]:
    """
    Split a structured character spec into (visual_spec, negative_prompt).
    The NEGATIVE: line is extracted so it can be sent as a separate API param.
    Everything else is the visual spec that gets prepended to the scene prompt.
    The negative prompt is deduplicated and capped to prevent LLM repetition.
    """
    if not character_spec:
        return "", ""

    neg_match = _NEGATIVE_RE.search(character_spec)
    if neg_match:
        negative_prompt = neg_match.group(1).strip()
        visual_spec = _NEGATIVE_RE.sub("", character_spec).strip()
    else:
        negative_prompt = ""
        visual_spec = character_spec.strip()

    if negative_prompt:
        negative_prompt = _dedup_and_cap(negative_prompt)

    return visual_spec, negative_prompt


def _apply_character_spec(prompt: str, character_spec: str) -> str:
    """Prepend the visual portion of the character spec directly into the prompt."""
    if not character_spec:
        return prompt
    visual_spec, _ = parse_character_spec(character_spec)
    if not visual_spec:
        return prompt
    return f"{visual_spec}\n\nSCENE: {prompt}"


async def run_text_to_image_phase(pipeline_id: str) -> dict:
    """
    Call text_to_image for every scene in parallel.
    Prepends the character consistency spec to each scene prompt.
    Passes negative_prompt and a fixed seed for visual consistency.
    Updates each scene's image_path and status in DB as results come in.
    Sets pipeline status to 'images_ready' when all done.
    """
    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")

    character_spec = state.get("character_spec", "")
    pipeline_seed = state.get("pipeline_seed", -1)
    _, negative_prompt = parse_character_spec(character_spec)
    aspect_ratio = state.get("aspect_ratio", "16:9")
    dims = RESOLUTION_MAP.get(aspect_ratio, RESOLUTION_MAP["16:9"])

    async def generate_one(scene: dict) -> None:
        enriched_prompt = _apply_character_spec(scene["prompt"], character_spec)
        tool_args = {
            "prompt": enriched_prompt,
            "height": dims["height"],
            "width": dims["width"],
        }
        if negative_prompt:
            tool_args["negative_prompt"] = negative_prompt
        if pipeline_seed >= 0:
            tool_args["seed"] = pipeline_seed
        try:
            result = await _call_mcp_tool("text_to_image", tool_args)
            if result.get("success") and result.get("output_path"):
                await update_scene(pipeline_id, scene["id"], {
                    "image_path": result["output_path"],
                    "status": "generated",
                })
            else:
                await update_scene(pipeline_id, scene["id"], {
                    "status": "failed",
                    "error": result.get("error", "Generation failed"),
                })
        except Exception as exc:
            await update_scene(pipeline_id, scene["id"], {
                "status": "failed",
                "error": str(exc),
            })

    await asyncio.gather(*[generate_one(s) for s in state["scenes"]])
    await update_pipeline_status(pipeline_id, "images_ready")
    return await load_state(pipeline_id)


async def run_image_to_video_phase(pipeline_id: str, approved_ids: list) -> dict:
    """
    Call image_to_video for every approved scene in parallel.
    Retries once on timeout. Sets pipeline status to 'clips_ready' when done.
    """
    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")

    await update_pipeline_status(pipeline_id, "approved")
    approved_scenes = [s for s in state["scenes"] if s["id"] in approved_ids]

    clip_duration = state.get("clip_duration") or KLING_DEFAULT_DURATION
    print(f"[Pipeline] Using clip_duration={clip_duration}s for {len(approved_scenes)} scenes (parallel)")

    async def convert_one(scene: dict) -> None:
        succeeded = False
        last_error = "unknown"
        for attempt in range(2):
            try:
                result = await asyncio.wait_for(
                    _call_mcp_tool("image_to_video", {
                        "prompt": scene["prompt"],
                        "image_path": scene["image_path"],
                        "duration": clip_duration,
                        "scene_number": scene["id"],
                    }),
                    timeout=660.0,
                )
                if result.get("success") and result.get("output_path"):
                    await update_scene(pipeline_id, scene["id"], {
                        "clip_path": result["output_path"],
                        "status": "clip_ready",
                    })
                    succeeded = True
                    break
                else:
                    last_error = result.get("error", "Video generation failed")
            except asyncio.TimeoutError:
                last_error = "timeout"
            except Exception as exc:
                await update_scene(pipeline_id, scene["id"], {
                    "status": "failed",
                    "error": str(exc),
                })
                return

        if not succeeded:
            await update_scene(pipeline_id, scene["id"], {
                "status": "failed",
                "error": last_error,
            })

    await asyncio.gather(*[convert_one(s) for s in approved_scenes])
    await update_pipeline_status(pipeline_id, "clips_ready")
    return await load_state(pipeline_id)


async def run_auto_qa_phase(pipeline_id: str, max_retries: int = 2) -> dict:
    """
    Auto mode only: check scene generation results, auto-regenerate failures.
    Uses the LLM-based QA check for prompt alignment, then retries failed or
    flagged scenes up to *max_retries* times.  Sets status to 'qa_passed'.
    """
    from modules.agent import qa_check_scenes

    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")

    await update_pipeline_status(pipeline_id, "qa_checking")
    character_spec = state.get("character_spec", "")
    pipeline_seed = state.get("pipeline_seed", -1)
    _, negative_prompt = parse_character_spec(character_spec)
    aspect_ratio = state.get("aspect_ratio", "16:9")
    dims = RESOLUTION_MAP.get(aspect_ratio, RESOLUTION_MAP["16:9"])

    for attempt in range(max_retries):
        state = await load_state(pipeline_id)
        scenes = state["scenes"]

        hard_failures = [s for s in scenes if s["status"] == "failed"]
        qa_flagged_ids = qa_check_scenes(character_spec, scenes)
        regen_ids = {s["id"] for s in hard_failures} | set(qa_flagged_ids)

        if not regen_ids:
            break

        print(f"[Pipeline QA] Attempt {attempt + 1}: regenerating scenes {sorted(regen_ids)}")

        async def regenerate_one(scene: dict) -> None:
            enriched_prompt = _apply_character_spec(scene["prompt"], character_spec)
            tool_args = {
                "prompt": enriched_prompt,
                "height": dims["height"],
                "width": dims["width"],
            }
            if negative_prompt:
                tool_args["negative_prompt"] = negative_prompt
            if pipeline_seed >= 0:
                tool_args["seed"] = pipeline_seed
            try:
                result = await _call_mcp_tool("text_to_image", tool_args)
                if result.get("success") and result.get("output_path"):
                    await update_scene(pipeline_id, scene["id"], {
                        "image_path": result["output_path"],
                        "status": "generated",
                        "error": None,
                    })
                else:
                    await update_scene(pipeline_id, scene["id"], {
                        "status": "failed",
                        "error": result.get("error", "Regeneration failed"),
                    })
            except Exception as exc:
                await update_scene(pipeline_id, scene["id"], {
                    "status": "failed",
                    "error": str(exc),
                })

        to_regen = [s for s in scenes if s["id"] in regen_ids]
        await asyncio.gather(*[regenerate_one(s) for s in to_regen])

    await update_pipeline_status(pipeline_id, "qa_passed")
    return await load_state(pipeline_id)


async def run_full_auto_pipeline(pipeline_id: str) -> str:
    """
    Auto mode: run the entire pipeline without user intervention.
    Chains: images → QA → video clips → merge.
    """
    await run_text_to_image_phase(pipeline_id)
    await run_auto_qa_phase(pipeline_id)

    state = await load_state(pipeline_id)
    all_generated = [s["id"] for s in state["scenes"] if s["status"] == "generated"]

    if not all_generated:
        await update_pipeline_status(pipeline_id, "failed")
        raise RuntimeError("No scenes were successfully generated after QA.")

    await run_image_to_video_phase(pipeline_id, all_generated)
    return await merge_clips(pipeline_id)


async def merge_clips(pipeline_id: str) -> str:
    """
    Merge all clip_ready scene clips into a single video using ffmpeg concat.
    Clips are sorted by scene ID so they always appear in story order.
    Returns the local path of the final merged video.
    """
    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")

    ready_scenes = sorted(
        [s for s in state["scenes"] if s["status"] == "clip_ready"],
        key=lambda s: s["id"],
    )
    if not ready_scenes:
        raise ValueError("No clips available to merge")

    concat_list_path = f"/tmp/concat_{pipeline_id}.txt"
    output_path = str(OUTPUT_DIR / f"final_{pipeline_id}.mp4")

    with open(concat_list_path, "w") as f:
        f.write("\n".join([f"file '{s['clip_path']}'" for s in ready_scenes]))

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", concat_list_path, "-c", "copy", output_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()

    try:
        os.remove(concat_list_path)
    except OSError:
        pass

    if proc.returncode != 0:
        await update_pipeline_status(pipeline_id, "failed")
        raise RuntimeError(f"ffmpeg merge failed: {stderr.decode()}")

    await update_pipeline_status(pipeline_id, "done")
    await persist_completed_pipeline(pipeline_id, final_video_url=output_path)
    return output_path


async def merge_approved_clips(pipeline_id: str, approved_scene_ids: list) -> str:
    """
    Merge only the user-approved clips (from the clip review step) in scene order.
    Returns the local path of the final merged video.
    """
    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")

    approved_set = set(approved_scene_ids)
    scenes_to_merge = sorted(
        [s for s in state["scenes"] if s["id"] in approved_set and s["status"] == "clip_ready"],
        key=lambda s: s["id"],
    )
    if not scenes_to_merge:
        raise ValueError("No approved clip_ready scenes to merge")

    concat_list_path = f"/tmp/concat_{pipeline_id}.txt"
    output_path = str(OUTPUT_DIR / f"final_{pipeline_id}.mp4")

    with open(concat_list_path, "w") as f:
        f.write("\n".join([f"file '{s['clip_path']}'" for s in scenes_to_merge]))

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", concat_list_path, "-c", "copy", output_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()

    try:
        os.remove(concat_list_path)
    except OSError:
        pass

    if proc.returncode != 0:
        await update_pipeline_status(pipeline_id, "failed")
        raise RuntimeError(f"ffmpeg merge failed: {stderr.decode()}")

    await update_pipeline_status(pipeline_id, "done")
    await persist_completed_pipeline(pipeline_id, final_video_url=output_path)
    return output_path
