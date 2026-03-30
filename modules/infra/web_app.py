from __future__ import annotations

import json
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from modules.agent import ErosAgent, is_pipeline_intent, decompose_into_scenes
from modules.config import WEB_HOST, WEB_PORT
from modules.memory import session_manager
from modules.paths import OUTPUT_DIR, UPLOAD_DIR
from modules.pipeline import generate_pipeline_id, merge_clips, run_image_to_video_phase, run_text_to_image_phase, start_pipeline
from modules.pipeline_memory import load_state, update_scene, get_user_history


BASE_DIR = Path(__file__).resolve().parent

TEMPLATES_DIR = BASE_DIR / "web" / "templates"
STATIC_DIR = BASE_DIR / "web" / "static"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Eros Automation UI")
agent = ErosAgent()
executor = ThreadPoolExecutor(max_workers=2)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

FACE_SWAP_INTENT_RE = re.compile(
    r"\b(face\s*swap|swap\s*faces?|faceswap|face\s+swapping|swap\s+my\s+face|put\s+my\s+face|replace\s+face)\b",
    re.IGNORECASE,
)


def _is_face_swap_intent(message: str) -> bool:
    return bool(FACE_SWAP_INTENT_RE.search((message or "").strip()))


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.on_event("startup")
async def _startup_warmup() -> None:
    agent.warmup()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.post("/api/chat")
async def api_chat(
    message: str = Form(""),
    session_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    message = (message or "").strip()
    if not message and not file:
        raise HTTPException(status_code=400, detail="message or file required")

    if _is_face_swap_intent(message):
        return {
            "session_id": session_id,
            "response_text": "Please upload your source image and target image.",
            "output_images": [],
            "output_audios": [],
            "success": True,
            "face_swap_start": True,
        }

    image_path = ""
    audio_path = ""
    if file and file.filename:
        ext = os.path.splitext(file.filename)[1].lower()
        content = await file.read()
        if ext in {".jpg", ".jpeg", ".png", ".webp"}:
            path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
            path.write_bytes(content)
            image_path = str(path.resolve())
        elif ext in {".wav", ".mp3", ".ogg", ".m4a", ".flac", ".webm"}:
            path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
            path.write_bytes(content)
            audio_path = str(path.resolve())

    if session_id and not session_manager.get_session(session_id):
        session_id = None
    if not session_id:
        session_id = agent.new_session()

    # ── Agentic Video Pipeline routing ────────────────────────────────────────
    # Fires only when: no file uploaded + user clearly asks for multi-scene video
    if not image_path and not audio_path and is_pipeline_intent(message):
        pipeline_id = generate_pipeline_id()
        loop = __import__("asyncio").get_event_loop()
        try:
            scene_plan = await loop.run_in_executor(
                executor, lambda: decompose_into_scenes(message)
            )
        except Exception as exc:
            return {
                "session_id": session_id,
                "response_text": f"Sorry, I couldn't plan the scenes: {exc}",
                "output_images": [], "output_audios": [], "output_videos": [],
                "success": False,
                "pipeline_started": False,
            }

        clip_duration = scene_plan.pop("clip_duration", "5")
        target_duration = scene_plan.pop("target_duration", None)
        estimated_total = scene_plan.pop("estimated_total", None)

        await start_pipeline(
            message, scene_plan, pipeline_id,
            user_id="default_user",
            clip_duration=clip_duration,
        )
        __import__("asyncio").create_task(run_text_to_image_phase(pipeline_id))

        n = len(scene_plan.get("scenes", []))
        duration_note = ""
        if estimated_total:
            if estimated_total >= 60:
                mins = estimated_total // 60
                secs = estimated_total % 60
                duration_note = (
                    f" (~{mins}m{secs}s estimated)"
                    if secs else f" (~{mins} min estimated)"
                )
            else:
                duration_note = f" (~{estimated_total}s estimated)"

        return {
            "session_id": session_id,
            "response_text": (
                f"Planning {n} scene{'s' if n != 1 else ''} for your video{duration_note}. "
                "Generating images now — I'll show them to you shortly."
            ),
            "output_images": [], "output_audios": [], "output_videos": [],
            "success": True,
            "pipeline_started": True,
            "pipeline_id": pipeline_id,
        }
    # ─────────────────────────────────────────────────────────────────────────

    def run_agent():
        return agent.process(
            session_id=session_id,
            user_prompt=message or "(file attached)",
            image_path=image_path,
            audio_path=audio_path,
            user_id="default_user",
        )

    loop = __import__("asyncio").get_event_loop()
    result = await loop.run_in_executor(executor, run_agent)

    output_images = result.get("output_images") or []
    output_audios = result.get("output_audios") or []
    output_videos = result.get("output_videos") or []

    image_urls = []
    for p in output_images:
        if p and os.path.isfile(p):
            image_urls.append(f"/api/output?file={os.path.basename(p)}")

    audio_urls = []
    for p in output_audios:
        if p and os.path.isfile(p):
            audio_urls.append(f"/api/output?file={os.path.basename(p)}")

    video_urls = []
    for p in output_videos:
        if p and os.path.isfile(p):
            video_urls.append(f"/api/output?file={os.path.basename(p)}")

    return {
        "session_id": result.get("session_id", session_id),
        "response_text": result.get("response_text", ""),
        "output_images": image_urls,
        "output_audios": audio_urls,
        "output_videos": video_urls,
        "success": result.get("success", False),
        "face_swap_start": False,
    }


@app.get("/api/output")
async def serve_output(file: str):
    file = file.strip()
    if not file or ".." in file:
        raise HTTPException(status_code=400, detail="invalid file")

    path = (OUTPUT_DIR / file).resolve()
    if not str(path).startswith(str(OUTPUT_DIR.resolve())):
        raise HTTPException(status_code=400, detail="invalid path")

    if path.is_file():
        return FileResponse(path, media_type=None, filename=path.name)

    raise HTTPException(status_code=404, detail="file not found")


# ── Face Swap endpoints (bypass LLM — direct interactive flow) ─────────────────


@app.post("/api/face-swap/detect")
async def face_swap_detect_api(
    source: UploadFile = File(...),
    target: UploadFile = File(...),
):
    src_ext = os.path.splitext(source.filename or "img.jpg")[1].lower() or ".jpg"
    tgt_ext = os.path.splitext(target.filename or "img.jpg")[1].lower() or ".jpg"

    src_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{src_ext}"
    tgt_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{tgt_ext}"

    src_path.write_bytes(await source.read())
    tgt_path.write_bytes(await target.read())

    def _detect():
        import cv2

        from modules.face_swap.triton_face_swap import (
            TritonFaceSwapClient,
            save_face_previews,
        )

        src_img = cv2.imread(str(src_path))
        tgt_img = cv2.imread(str(tgt_path))
        if src_img is None:
            raise RuntimeError("Could not read source image")
        if tgt_img is None:
            raise RuntimeError("Could not read target image")

        client = TritonFaceSwapClient()
        _, src_kpss = client.detect_faces(src_img)
        _, tgt_kpss = client.detect_faces(tgt_img)

        if len(src_kpss) == 0:
            raise RuntimeError("No face detected in source image")
        if len(tgt_kpss) == 0:
            raise RuntimeError("No face detected in target image")

        session_tag = uuid.uuid4().hex[:8]
        preview_dir = OUTPUT_DIR / f"faceswap_{session_tag}"
        preview_dir.mkdir(parents=True, exist_ok=True)

        src_previews = save_face_previews(
            src_img, src_kpss, output_dir=preview_dir, prefix="src"
        )
        tgt_previews = save_face_previews(
            tgt_img, tgt_kpss, output_dir=preview_dir, prefix="tgt"
        )

        subdir = f"faceswap_{session_tag}"
        src_urls = [
            f"/api/output?file={subdir}/{os.path.basename(p)}" for p in src_previews
        ]
        tgt_urls = [
            f"/api/output?file={subdir}/{os.path.basename(p)}" for p in tgt_previews
        ]

        return {
            "success": True,
            "source_path": str(src_path.resolve()),
            "target_path": str(tgt_path.resolve()),
            "source_faces": int(len(src_kpss)),
            "target_faces": int(len(tgt_kpss)),
            "source_preview_urls": src_urls,
            "target_preview_urls": tgt_urls,
            "error": None,
        }

    try:
        loop = __import__("asyncio").get_event_loop()
        return await loop.run_in_executor(executor, _detect)
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/face-swap/execute")
async def face_swap_execute_api(
    source_path: str = Form(...),
    target_path: str = Form(...),
    mappings: str = Form(...),
    use_gfpgan: bool = Form(True),
    enhancer_blend: float = Form(0.5),
):
    try:
        mappings_dict = {int(k): int(v) for k, v in json.loads(mappings).items()}
    except Exception:
        return {
            "success": False,
            "error": 'Invalid mappings format. Expected JSON like {"0": 1}',
        }

    if not mappings_dict:
        return {"success": False, "error": "Mappings must contain at least one entry."}

    def _execute():
        from modules.face_swap.triton_face_swap import swap_images

        result = swap_images(
            source_image_path=source_path,
            target_image_path=target_path,
            base_output_dir=OUTPUT_DIR,
            mappings=mappings_dict,
            use_gfpgan=use_gfpgan,
            enhancer_blend=enhancer_blend,
        )

        out_path = result["output_path"]
        rel = os.path.relpath(out_path, str(OUTPUT_DIR.resolve()))
        return {
            "success": True,
            "output_url": f"/api/output?file={rel}",
            "output_path": out_path,
            "error": None,
        }

    try:
        loop = __import__("asyncio").get_event_loop()
        return await loop.run_in_executor(executor, _execute)
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── Agentic Video Pipeline endpoints (new — existing endpoints untouched) ─────

@app.get("/pipeline/{pipeline_id}/status")
async def pipeline_status(pipeline_id: str):
    """Frontend polls this every 2 s to track pipeline progress."""
    state = await load_state(pipeline_id)
    if not state:
        return JSONResponse({"error": "Pipeline not found"}, status_code=404)

    # Convert local file paths → /api/output URLs for the frontend
    for scene in state.get("scenes", []):
        img = scene.get("image_path")
        if img and os.path.isfile(img):
            rel = os.path.relpath(img, str(OUTPUT_DIR.resolve()))
            scene["image_url"] = f"/api/output?file={rel}"
        else:
            scene["image_url"] = None

        clip = scene.get("clip_path")
        if clip and os.path.isfile(clip):
            rel = os.path.relpath(clip, str(OUTPUT_DIR.resolve()))
            scene["clip_url"] = f"/api/output?file={rel}"
        else:
            scene["clip_url"] = None

    # Attach final video URL when pipeline is done
    if state.get("status") == "done":
        final_path = str(OUTPUT_DIR / f"final_{pipeline_id}.mp4")
        if os.path.isfile(final_path):
            state["final_video_url"] = f"/api/output?file=final_{pipeline_id}.mp4"

    return state


@app.post("/pipeline/{pipeline_id}/approve")
async def pipeline_approve(pipeline_id: str, request: Request):
    """
    User approves scene images.
    Triggers image-to-video phase + ffmpeg merge in background.
    """
    body = await request.json()
    approved_ids = body.get("approved_scene_ids", [])

    if not approved_ids:
        return JSONResponse({"error": "No scenes approved"}, status_code=400)

    state = await load_state(pipeline_id)
    if not state:
        return JSONResponse({"error": "Pipeline not found"}, status_code=404)

    async def _run_video_and_merge():
        try:
            await run_image_to_video_phase(pipeline_id, approved_ids)
            await merge_clips(pipeline_id)
        except Exception as exc:
            print(f"[Pipeline] Video/merge error for {pipeline_id}: {exc}")
            from modules.pipeline_memory import update_pipeline_status
            await update_pipeline_status(pipeline_id, "failed")

    __import__("asyncio").create_task(_run_video_and_merge())

    skipped = len(state["scenes"]) - len(approved_ids)
    return {
        "message": "Approved. Generating video clips...",
        "approved_count": len(approved_ids),
        "skipped_count": skipped,
        "warning": (
            f"{skipped} scene(s) skipped — final video will be shorter."
            if skipped else None
        ),
    }


@app.post("/pipeline/{pipeline_id}/regenerate/{scene_id}")
async def pipeline_regenerate_scene(pipeline_id: str, scene_id: int):
    """Re-run text_to_image for a single rejected/failed scene."""
    state = await load_state(pipeline_id)
    if not state:
        return JSONResponse({"error": "Pipeline not found"}, status_code=404)

    scene = next((s for s in state["scenes"] if s["id"] == scene_id), None)
    if not scene:
        return JSONResponse({"error": "Scene not found"}, status_code=404)

    async def _regen():
        from modules.pipeline import _call_mcp_tool
        try:
            result = await _call_mcp_tool("text_to_image", {"prompt": scene["prompt"]})
            if result.get("success") and result.get("output_path"):
                await update_scene(pipeline_id, scene_id, {
                    "image_path": result["output_path"],
                    "status": "generated",
                    "error": None,
                })
            else:
                await update_scene(pipeline_id, scene_id, {
                    "status": "failed",
                    "error": result.get("error", "Regeneration failed"),
                })
        except Exception as exc:
            await update_scene(pipeline_id, scene_id, {
                "status": "failed",
                "error": str(exc),
            })

    __import__("asyncio").create_task(_regen())
    return {"message": f"Regenerating scene {scene_id}..."}


@app.get("/pipeline/history/{user_id}")
async def user_pipeline_history(user_id: str, limit: int = 10):
    """Return past completed pipelines for a user (from pipeline_history table)."""
    history = await get_user_history(user_id, limit)
    return {"history": history}

# ── End pipeline endpoints ─────────────────────────────────────────────────────


def main() -> None:
    import uvicorn

    uvicorn.run("app:app", host=WEB_HOST, port=WEB_PORT, reload=False)


if __name__ == "__main__":
    main()

