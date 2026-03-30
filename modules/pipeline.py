"""
Agentic Video Pipeline — phase controllers.

Flow:
  start_pipeline()           → create initial state in DB
  run_text_to_image_phase()  → call text_to_image MCP tool per scene (parallel)
  run_image_to_video_phase() → call image_to_video MCP tool per approved scene (sequential)
  merge_clips()              → ffmpeg concat → final video
"""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime

from mcp import ClientSession
from mcp.client.sse import sse_client

from modules.config import KLING_DEFAULT_DURATION, MCP_SERVER_URL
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
) -> dict:
    """Create initial pipeline state and persist to DB."""
    state = {
        "pipeline_id": pipeline_id,
        "user_id": user_id,
        "original_prompt": original_prompt,
        "status": "pending",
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


async def run_text_to_image_phase(pipeline_id: str) -> dict:
    """
    Call text_to_image for every scene in parallel.
    Updates each scene's image_path and status in DB as results come in.
    Sets pipeline status to 'images_ready' when all done.
    """
    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")

    async def generate_one(scene: dict) -> None:
        try:
            result = await _call_mcp_tool("text_to_image", {"prompt": scene["prompt"]})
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
    Call image_to_video for each approved scene SEQUENTIALLY (API rate limits).
    Retries once on timeout. Sets pipeline status to 'clips_ready' when done.
    """
    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")

    await update_pipeline_status(pipeline_id, "approved")
    approved_scenes = [s for s in state["scenes"] if s["id"] in approved_ids]

    clip_duration = state.get("clip_duration") or KLING_DEFAULT_DURATION
    print(f"[Pipeline] Using clip_duration={clip_duration}s for {len(approved_scenes)} scenes")

    for scene in approved_scenes:
        succeeded = False
        for attempt in range(2):  # retry once on failure/timeout
            try:
                result = await asyncio.wait_for(
                    _call_mcp_tool("image_to_video", {
                        "prompt": scene["prompt"],
                        "image_path": scene["image_path"],
                        "duration": clip_duration,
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
                succeeded = True  # don't retry non-timeout exceptions
                break

        if not succeeded:
            await update_scene(pipeline_id, scene["id"], {
                "status": "failed",
                "error": last_error,
            })

    await update_pipeline_status(pipeline_id, "clips_ready")
    return await load_state(pipeline_id)


async def merge_clips(pipeline_id: str) -> str:
    """
    Merge all clip_ready scene clips into a single video using ffmpeg concat.
    Returns the local path of the final merged video.
    """
    state = await load_state(pipeline_id)
    if not state:
        raise ValueError(f"Pipeline {pipeline_id} not found")

    ready_scenes = [s for s in state["scenes"] if s["status"] == "clip_ready"]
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
