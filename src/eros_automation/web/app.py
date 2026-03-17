import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from eros_automation.agent.eros_agent import ErosAgent
from eros_automation.config.settings import WEB_HOST, WEB_PORT
from eros_automation.memory.store import session_manager


def _project_root() -> Path:
    # .../Eros Automation/src/eros_automation/web/app.py -> root is parents[3]
    return Path(__file__).resolve().parents[3]


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _project_root()

DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Eros Automation UI")
agent = ErosAgent()
executor = ThreadPoolExecutor(max_workers=2)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    index_path = BASE_DIR / "templates" / "index.html"
    return index_path.read_text(encoding="utf-8")


@app.post("/api/chat")
async def api_chat(
    message: str = Form(""),
    session_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    message = (message or "").strip()
    if not message and not file:
        raise HTTPException(status_code=400, detail="message or file required")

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

    image_urls = []
    for p in output_images:
        if p and os.path.isfile(p):
            image_urls.append(f"/api/output?file={os.path.basename(p)}")

    audio_urls = []
    for p in output_audios:
        if p and os.path.isfile(p):
            audio_urls.append(f"/api/output?file={os.path.basename(p)}")

    return {
        "session_id": result.get("session_id", session_id),
        "response_text": result.get("response_text", ""),
        "output_images": image_urls,
        "output_audios": audio_urls,
        "success": result.get("success", False),
    }


@app.get("/api/output")
async def serve_output(file: str):
    if "/" in file or "\\" in file or not file.strip():
        raise HTTPException(status_code=400, detail="invalid file")

    path = OUTPUT_DIR / file.strip()
    if path.is_file():
        return FileResponse(path, media_type=None, filename=file)

    raise HTTPException(status_code=404, detail="file not found")


def main() -> None:
    import uvicorn

    uvicorn.run("eros_automation.web.app:app", host=WEB_HOST, port=WEB_PORT, reload=False)


if __name__ == "__main__":
    main()

