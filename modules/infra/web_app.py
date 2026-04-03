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

from modules.agent import (
    ErosAgent,
    build_character_consistency_spec,
    decompose_into_scenes,
    is_pipeline_intent,
)
from modules.config import KLING_DEFAULT_DURATION, RESOLUTION_MAP, WEB_HOST, WEB_PORT
from modules.memory import session_manager
from modules.paths import OUTPUT_DIR, UPLOAD_DIR
from modules.pipeline import (
    _apply_character_spec,
    _call_mcp_tool,
    generate_pipeline_id,
    merge_clips,
    merge_approved_clips,
    run_full_auto_pipeline,
    run_image_to_video_phase,
    run_text_to_image_phase,
    start_pipeline,
)
from modules.pipeline_memory import load_state, update_scene, get_user_history


BASE_DIR = Path(__file__).resolve().parent

TEMPLATES_DIR = BASE_DIR / "web" / "templates"
STATIC_DIR = BASE_DIR / "web" / "static"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Eros Automation UI")
agent = ErosAgent()
# max_workers=1 — the LLM (device_map="auto") is not thread-safe; serialise
# all blocking inference tasks through a single thread.  The _inference_lock
# in inference.py provides a second layer of protection.
executor = ThreadPoolExecutor(max_workers=1)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

FACE_SWAP_INTENT_RE = re.compile(
    r"\b(face\s*swap|swap\s*faces?|faceswap|face\s+swapping|swap\s+my\s+face|put\s+my\s+face|replace\s+face)\b",
    re.IGNORECASE,
)


def _is_face_swap_intent(message: str) -> bool:
    return bool(FACE_SWAP_INTENT_RE.search((message or "").strip()))


# ── Aspect ratio helpers ───────────────────────────────────────────────────────
_VALID_RATIOS = {"1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"}
_RATIO_RE = re.compile(r'\b(\d+:\d+)\b')

# Text-to-image intent detection (web-layer, no LLM)
_IMAGE_GEN_VERB_RE = re.compile(
    r'^(generate|create|draw|make|produce|render|paint)\b',
    re.IGNORECASE,
)
_IMAGE_GEN_NOUN_RE = re.compile(
    r'\b(image|picture|photo|illustration|artwork|portrait|drawing|painting)\b',
    re.IGNORECASE,
)
_EDITING_PRONOUN_RE = re.compile(
    r'\b(it|this|the image|the photo|my image|my photo|this image|this photo)\b',
    re.IGNORECASE,
)


def _extract_ratio(text: str) -> Optional[str]:
    """Return the first valid aspect ratio found in text, or None."""
    for m in _RATIO_RE.finditer(text or ""):
        if m.group(1) in _VALID_RATIOS:
            return m.group(1)
    return None


def _is_text_to_image_intent(text: str) -> bool:
    """
    Return True when the message is a text-to-image generation request.
    Excludes pipeline (video), face-swap, and image-editing intents.
    """
    t = (text or "").strip()
    if not t:
        return False
    if is_pipeline_intent(t):
        return False
    if _is_face_swap_intent(t):
        return False
    if _EDITING_PRONOUN_RE.search(t):   # editing an existing uploaded image
        return False
    if _IMAGE_GEN_NOUN_RE.search(t):    # explicit image noun
        return True
    if _IMAGE_GEN_VERB_RE.match(t):     # starts with generation verb ("generate a labrador")
        return True
    return False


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
    pipeline_mode: Optional[str] = Form("manual"),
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

    # ── 1. Resume pending text-to-image: user is providing the aspect ratio ──
    pending = session_manager.get_pending(session_id)
    if pending and pending.get("awaiting_ratio_for") == "text_to_image":
        ratio = _extract_ratio(message)
        if not ratio:
            return {
                "session_id": session_id,
                "response_text": (
                    "Please provide a valid aspect ratio to continue: "
                    "1:1, 16:9, 9:16, 4:3, 3:4, 3:2, or 2:3."
                ),
                "output_images": [], "output_audios": [], "output_videos": [],
                "success": True,
            }
        session_manager.clear_pending(session_id)
        original_prompt = pending["image_prompt"]
        dims = RESOLUTION_MAP[ratio]
        # Record this turn in session history before generating
        session_manager.add_message(session_id=session_id, role="user", content=message)
        try:
            result = await _call_mcp_tool("text_to_image", {
                "prompt": original_prompt,
                "height": dims["height"],
                "width": dims["width"],
            })
        except Exception as exc:
            return {
                "session_id": session_id,
                "response_text": f"Image generation failed: {exc}",
                "output_images": [], "output_audios": [], "output_videos": [],
                "success": False,
            }
        image_url = None
        if result.get("success") and result.get("output_path"):
            out_path = result["output_path"]
            if os.path.isfile(out_path):
                image_url = f"/api/output?file={os.path.basename(out_path)}"
        reply = f"Here is your generated image ({ratio})." if image_url else f"Image generation failed: {result.get('error', 'unknown error')}"
        session_manager.add_message(session_id=session_id, role="assistant", content=reply)
        return {
            "session_id": session_id,
            "response_text": reply,
            "output_images": [image_url] if image_url else [],
            "output_audios": [], "output_videos": [],
            "success": bool(image_url),
        }

    # ── 2. Resume pending pipeline (manual mode): user is providing the ratio ─
    if pending and pending.get("awaiting_ratio_for") == "pipeline":
        ratio = _extract_ratio(message)
        if not ratio:
            return {
                "session_id": session_id,
                "response_text": (
                    "Please provide a valid aspect ratio to continue: "
                    "1:1, 16:9, 9:16, 4:3, 3:4, 3:2, or 2:3."
                ),
                "output_images": [], "output_audios": [], "output_videos": [],
                "success": True,
                "pipeline_started": False,
            }
        session_manager.clear_pending(session_id)
        pd = pending["pipeline_data"]
        pipeline_id = pd["pipeline_id"]
        scene_plan = pd["scene_plan"]
        mode = pd["mode"]
        character_spec = pd["character_spec"]
        clip_duration = pd["clip_duration"]
        estimated_total = pd.get("estimated_total")
        n = len(scene_plan.get("scenes", []))
        duration_note = ""
        if estimated_total:
            if estimated_total >= 60:
                mins, secs = divmod(estimated_total, 60)
                duration_note = f" (~{mins}m{secs}s estimated)" if secs else f" (~{mins} min estimated)"
            else:
                duration_note = f" (~{estimated_total}s estimated)"
        await start_pipeline(
            pd["original_prompt"], scene_plan, pipeline_id,
            user_id="default_user",
            clip_duration=clip_duration,
            mode=mode,
            character_spec=character_spec,
            aspect_ratio=ratio,
        )
        __import__("asyncio").create_task(run_text_to_image_phase(pipeline_id))
        return {
            "session_id": session_id,
            "response_text": (
                f"Using {ratio}. Generating {n} scene image{'s' if n != 1 else ''}"
                f"{duration_note} — I'll show them shortly for review."
            ),
            "output_images": [], "output_audios": [], "output_videos": [],
            "success": True,
            "pipeline_started": True,
            "pipeline_id": pipeline_id,
            "pipeline_mode": "manual",
        }

    # ── 3. Text-to-image intent intercepted at web layer (bypasses LLM) ──────
    if not image_path and not audio_path and _is_text_to_image_intent(message):
        ratio = _extract_ratio(message)
        if not ratio:
            # No ratio in message → ask, save pending
            session_manager.set_pending(session_id, {
                "awaiting_ratio_for": "text_to_image",
                "image_prompt": message,
            })
            session_manager.add_message(session_id=session_id, role="user", content=message)
            reply = "Which aspect ratio do you prefer? (1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3)"
            session_manager.add_message(session_id=session_id, role="assistant", content=reply)
            return {
                "session_id": session_id,
                "response_text": reply,
                "output_images": [], "output_audios": [], "output_videos": [],
                "success": True,
            }
        # Ratio present in the same message → generate immediately
        dims = RESOLUTION_MAP[ratio]
        session_manager.add_message(session_id=session_id, role="user", content=message)
        try:
            result = await _call_mcp_tool("text_to_image", {
                "prompt": message,
                "height": dims["height"],
                "width": dims["width"],
            })
        except Exception as exc:
            return {
                "session_id": session_id,
                "response_text": f"Image generation failed: {exc}",
                "output_images": [], "output_audios": [], "output_videos": [],
                "success": False,
            }
        image_url = None
        if result.get("success") and result.get("output_path"):
            out_path = result["output_path"]
            if os.path.isfile(out_path):
                image_url = f"/api/output?file={os.path.basename(out_path)}"
        reply = f"Here is your generated image ({ratio})." if image_url else f"Image generation failed: {result.get('error', 'unknown error')}"
        session_manager.add_message(session_id=session_id, role="assistant", content=reply)
        return {
            "session_id": session_id,
            "response_text": reply,
            "output_images": [image_url] if image_url else [],
            "output_audios": [], "output_videos": [],
            "success": bool(image_url),
        }

    # ── 4. Agentic Video Pipeline routing ─────────────────────────────────────
    # Fires only when: no file uploaded + user clearly asks for multi-scene video
    if not image_path and not audio_path and is_pipeline_intent(message):
        mode = (pipeline_mode or "manual").strip().lower()
        if mode not in ("auto", "manual"):
            mode = "manual"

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
        scene_plan.pop("target_duration", None)
        estimated_total = scene_plan.pop("estimated_total", None)

        try:
            character_spec = await loop.run_in_executor(
                executor,
                lambda: build_character_consistency_spec(
                    message, scene_plan.get("scenes", [])
                ),
            )
        except Exception as exc:
            print(f"[Pipeline] Character spec generation failed, proceeding without: {exc}")
            character_spec = ""

        n = len(scene_plan.get("scenes", []))
        duration_note = ""
        if estimated_total:
            if estimated_total >= 60:
                mins, secs = divmod(estimated_total, 60)
                duration_note = f" (~{mins}m{secs}s estimated)" if secs else f" (~{mins} min estimated)"
            else:
                duration_note = f" (~{estimated_total}s estimated)"

        ratio = _extract_ratio(message)

        if mode == "auto":
            # AUTO: silently default to 16:9 if no ratio given
            ratio = ratio or "16:9"
            await start_pipeline(
                message, scene_plan, pipeline_id,
                user_id="default_user",
                clip_duration=clip_duration,
                mode=mode,
                character_spec=character_spec,
                aspect_ratio=ratio,
            )
            __import__("asyncio").create_task(_run_auto_pipeline_safe(pipeline_id))
            return {
                "session_id": session_id,
                "response_text": (
                    f"Auto mode: planning {n} scene{'s' if n != 1 else ''}{duration_note}. "
                    "I'll generate images, run quality checks, create video clips, "
                    "and deliver the final video — no action needed from you."
                ),
                "output_images": [], "output_audios": [], "output_videos": [],
                "success": True,
                "pipeline_started": True,
                "pipeline_id": pipeline_id,
                "pipeline_mode": "auto",
            }

        # MANUAL mode
        if not ratio:
            # No ratio → ask and park the pipeline plan in pending state
            session_manager.set_pending(session_id, {
                "awaiting_ratio_for": "pipeline",
                "pipeline_data": {
                    "pipeline_id": pipeline_id,
                    "original_prompt": message,
                    "scene_plan": scene_plan,
                    "mode": mode,
                    "character_spec": character_spec,
                    "clip_duration": clip_duration,
                    "estimated_total": estimated_total,
                },
            })
            return {
                "session_id": session_id,
                "response_text": (
                    "What aspect ratio do you want for the image before generating "
                    "the video? (1:1, 16:9, 9:16, 4:3, 3:4)"
                ),
                "output_images": [], "output_audios": [], "output_videos": [],
                "success": True,
                "pipeline_started": False,
            }

        # MANUAL mode with ratio present
        await start_pipeline(
            message, scene_plan, pipeline_id,
            user_id="default_user",
            clip_duration=clip_duration,
            mode=mode,
            character_spec=character_spec,
            aspect_ratio=ratio,
        )
        __import__("asyncio").create_task(run_text_to_image_phase(pipeline_id))
        return {
            "session_id": session_id,
            "response_text": (
                f"Planning {n} scene{'s' if n != 1 else ''} for your video{duration_note}. "
                "Generating images now — I'll show them to you shortly for review."
            ),
            "output_images": [], "output_audios": [], "output_videos": [],
            "success": True,
            "pipeline_started": True,
            "pipeline_id": pipeline_id,
            "pipeline_mode": "manual",
        }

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


async def _run_auto_pipeline_safe(pipeline_id: str) -> None:
    """Background wrapper for the full auto pipeline with error handling."""
    try:
        await run_full_auto_pipeline(pipeline_id)
    except Exception as exc:
        print(f"[Pipeline] Auto pipeline error for {pipeline_id}: {exc}")
        from modules.pipeline_memory import update_pipeline_status
        await update_pipeline_status(pipeline_id, "failed")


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

    if state.get("status") == "done":
        final_path = str(OUTPUT_DIR / f"final_{pipeline_id}.mp4")
        if os.path.isfile(final_path):
            state["final_video_url"] = f"/api/output?file=final_{pipeline_id}.mp4"

    # Don't leak the full character spec to the frontend
    state.pop("character_spec", None)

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

    async def _run_video_phase():
        try:
            await run_image_to_video_phase(pipeline_id, approved_ids)
        except Exception as exc:
            print(f"[Pipeline] Video phase error for {pipeline_id}: {exc}")
            from modules.pipeline_memory import update_pipeline_status
            await update_pipeline_status(pipeline_id, "failed")

    __import__("asyncio").create_task(_run_video_phase())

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
    """Re-run text_to_image for a single rejected/failed scene, with character spec."""
    state = await load_state(pipeline_id)
    if not state:
        return JSONResponse({"error": "Pipeline not found"}, status_code=404)

    scene = next((s for s in state["scenes"] if s["id"] == scene_id), None)
    if not scene:
        return JSONResponse({"error": "Scene not found"}, status_code=404)

    character_spec = state.get("character_spec", "")
    pipeline_seed = state.get("pipeline_seed", -1)
    aspect_ratio = state.get("aspect_ratio", "16:9")
    regen_dims = RESOLUTION_MAP.get(aspect_ratio, RESOLUTION_MAP["16:9"])

    async def _regen():
        from modules.pipeline import _call_mcp_tool, parse_character_spec
        enriched_prompt = _apply_character_spec(scene["prompt"], character_spec)
        _, negative_prompt = parse_character_spec(character_spec)
        tool_args = {
            "prompt": enriched_prompt,
            "height": regen_dims["height"],
            "width": regen_dims["width"],
        }
        if negative_prompt:
            tool_args["negative_prompt"] = negative_prompt
        if pipeline_seed >= 0:
            tool_args["seed"] = pipeline_seed
        try:
            result = await _call_mcp_tool("text_to_image", tool_args)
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


@app.post("/pipeline/{pipeline_id}/edit/{scene_id}")
async def pipeline_edit_scene(pipeline_id: str, scene_id: int, request: Request):
    """
    Apply a user-described edit to a single scene image using the Qwen Image Edit API.
    The edited image replaces the original in the pipeline state and is returned as a URL.
    """
    body = await request.json()
    edit_prompt = (body.get("edit_prompt") or "").strip()
    if not edit_prompt:
        return JSONResponse({"error": "edit_prompt is required"}, status_code=400)

    state = await load_state(pipeline_id)
    if not state:
        return JSONResponse({"error": "Pipeline not found"}, status_code=404)

    scene = next((s for s in state["scenes"] if s["id"] == scene_id), None)
    if not scene:
        return JSONResponse({"error": "Scene not found"}, status_code=404)

    image_path = scene.get("image_path")
    if not image_path or not os.path.isfile(image_path):
        return JSONResponse({"error": "Scene image not available for editing"}, status_code=400)

    def _edit():
        from modules.infra.qwen_api_client import call_scene_edit_api
        return call_scene_edit_api(image_path, edit_prompt)

    try:
        loop = __import__("asyncio").get_event_loop()
        new_image_path = await loop.run_in_executor(executor, _edit)
    except Exception as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=500)

    await update_scene(pipeline_id, scene_id, {
        "image_path": new_image_path,
        "status": "generated",
        "error": None,
    })

    rel = os.path.relpath(new_image_path, str(OUTPUT_DIR.resolve()))
    image_url = f"/api/output?file={rel}"
    return {"success": True, "image_url": image_url}


@app.post("/pipeline/{pipeline_id}/regenerate-clip/{scene_id}")
async def pipeline_regenerate_clip(pipeline_id: str, scene_id: int, request: Request):
    """
    Re-run image_to_video for a single clip.
    Optional body: { "instruction": "make it daytime" }
    If instruction is provided the LLM merges it with the original scene prompt
    before sending to Kling, so the user's intent is honoured precisely.
    """
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    instruction = (body.get("instruction") or "").strip()

    state = await load_state(pipeline_id)
    if not state:
        return JSONResponse({"error": "Pipeline not found"}, status_code=404)

    scene = next((s for s in state["scenes"] if s["id"] == scene_id), None)
    if not scene:
        return JSONResponse({"error": "Scene not found"}, status_code=404)

    image_path = scene.get("image_path")
    if not image_path or not os.path.isfile(image_path):
        return JSONResponse({"error": "Scene image not available for clip regeneration"}, status_code=400)

    clip_duration = state.get("clip_duration") or KLING_DEFAULT_DURATION
    original_prompt = scene["prompt"]

    # If the user gave an instruction, refine the prompt via LLM (blocking call → executor).
    if instruction:
        def _refine():
            from modules.agent import refine_clip_prompt
            return refine_clip_prompt(original_prompt, instruction)
        try:
            final_prompt = await __import__("asyncio").get_event_loop().run_in_executor(
                executor, _refine
            )
        except Exception as exc:
            print(f"[Pipeline] Prompt refinement failed, using original: {exc}")
            final_prompt = original_prompt
    else:
        final_prompt = original_prompt

    # Mark the scene as regenerating so the frontend can show the loading state.
    await update_scene(pipeline_id, scene_id, {"status": "regenerating", "error": None})

    async def _regen_clip():
        try:
            result = await __import__("asyncio").wait_for(
                _call_mcp_tool("image_to_video", {
                    "prompt": final_prompt,
                    "image_path": image_path,
                    "duration": clip_duration,
                    "scene_number": scene_id,
                }),
                timeout=660.0,
            )
            if result.get("success") and result.get("output_path"):
                await update_scene(pipeline_id, scene_id, {
                    "clip_path": result["output_path"],
                    "status": "clip_ready",
                    "error": None,
                })
            else:
                await update_scene(pipeline_id, scene_id, {
                    "status": "failed",
                    "error": result.get("error", "Clip regeneration failed"),
                })
        except Exception as exc:
            await update_scene(pipeline_id, scene_id, {
                "status": "failed",
                "error": str(exc),
            })

    __import__("asyncio").create_task(_regen_clip())
    return {"message": f"Regenerating clip for scene {scene_id}..."}


@app.post("/pipeline/{pipeline_id}/approve-clips")
async def pipeline_approve_clips(pipeline_id: str, request: Request):
    """
    User approves clips after the clip review step.
    Merges only the approved clips (in scene order) into the final video.
    """
    body = await request.json()
    approved_scene_ids = body.get("approved_scene_ids", [])

    if not approved_scene_ids:
        return JSONResponse({"error": "No clips approved"}, status_code=400)

    state = await load_state(pipeline_id)
    if not state:
        return JSONResponse({"error": "Pipeline not found"}, status_code=404)

    async def _merge():
        try:
            await merge_approved_clips(pipeline_id, approved_scene_ids)
        except Exception as exc:
            print(f"[Pipeline] Clip merge error for {pipeline_id}: {exc}")
            from modules.pipeline_memory import update_pipeline_status
            await update_pipeline_status(pipeline_id, "failed")

    __import__("asyncio").create_task(_merge())
    return {"message": "Merging approved clips into final video..."}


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

