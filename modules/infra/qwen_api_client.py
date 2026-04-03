"""
Hosted Qwen Image Edit API Client.

Ported 1:1 from the previous implementation and kept behavior-identical.
"""

from __future__ import annotations

import base64
import time
import uuid
from io import BytesIO

import requests
from PIL import Image

from modules.config import (
    COLORIZE_BASE_URL,
    COLORIZE_MODEL_NAME,
    EDIT_GUIDANCE_SCALE,
    EDIT_HEIGHT,
    EDIT_NUM_STEPS,
    EDIT_OUTPUT_TYPE,
    EDIT_POLL_INTERVAL,
    EDIT_POLL_TIMEOUT,
    EDIT_TRUE_CFG_SCALE,
    EDIT_USE_FAST_MODE,
    EDIT_WIDTH,
    QWEN_IMAGE_EDIT_BASE_URL,
    QWEN_IMAGE_EDIT_MODEL_NAME,
    SCENE_SWAP_BASE_URL,
    SCENE_SWAP_MODEL_NAME,
    SHAKTI_AUTH_TOKEN,
)
from modules.paths import OUTPUT_DIR


HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {SHAKTI_AUTH_TOKEN}",
}


def _resolve_edit_endpoints(operation: str) -> tuple[str, str, str]:
    """
    Resolve (submit_url, poll_url, model_name) for an image-edit style operation.

    - colorize + grayscale run on the Colorize endpoint/model.
    - background change runs on the Scene Swap endpoint/model.
    """
    op = (operation or "").strip().lower()
    if op in ("colorize", "grayscale"):
        base = COLORIZE_BASE_URL.rstrip("/")
        return f"{base}/submit", f"{base}/task-result", COLORIZE_MODEL_NAME
    if op in ("background", "scene_swap", "scene-swap", "background_change"):
        base = SCENE_SWAP_BASE_URL.rstrip("/")
        return f"{base}/submit", f"{base}/task-result", SCENE_SWAP_MODEL_NAME
    raise ValueError(f"Unknown image edit operation: {operation!r}")


def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def image_to_base64(image_path: str) -> str:
    """Convert any image file to base64 JPEG string."""
    with Image.open(image_path) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        buffer = BytesIO()
        img.save(buffer, format="JPEG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _save_output_image(url_or_b64: str, operation: str) -> str:
    """Save the result (URL or base64) to a local file. Returns absolute path."""
    _ensure_output_dir()
    timestamp = int(time.time())
    output_path = OUTPUT_DIR / f"{operation}_{timestamp}.png"

    if url_or_b64.startswith("http"):
        resp = requests.get(url_or_b64, timeout=60)
        resp.raise_for_status()
        output_path.write_bytes(resp.content)
    else:
        data = base64.b64decode(url_or_b64)
        output_path.write_bytes(data)

    return str(output_path.resolve())


def _poll_result(poll_url: str, correlation_id: str) -> dict:
    """Poll task result until SUCCESS or timeout."""
    start = time.time()
    while True:
        response = requests.get(
            poll_url,
            headers=HEADERS,
            params={"request_id": correlation_id},
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        status = data.get("status", "")
        print(f"  [Poll] status={status} correlation_id={correlation_id}")

        if status == "SUCCESS":
            return data
        if status == "FAILED":
            raise RuntimeError(f"Image edit task FAILED: {data}")
        if time.time() - start > EDIT_POLL_TIMEOUT:
            raise TimeoutError(
                f"Polling timed out after {EDIT_POLL_TIMEOUT}s for task {correlation_id}"
            )

        time.sleep(EDIT_POLL_INTERVAL)


def call_image_edit_api(image_path: str, prompt: str, operation: str = "colorize") -> str:
    """
    Call the hosted Qwen image editing API and save the first image to disk.

    Returns an absolute local file path.
    """
    print(f"\n[QwenEditAPI] Starting '{operation}' task...")
    print(f"  Image : {image_path}")
    print(f"  Prompt: {prompt[:80]}...")

    image_b64 = image_to_base64(image_path)
    request_id = str(uuid.uuid4())

    submit_url, poll_url, model_name = _resolve_edit_endpoints(operation)

    payload = {
        "name": model_name,
        "input_data": {
            "prompt": prompt,
            "images": image_b64,
            "request_id": request_id,
            "num_images_per_prompt": 1,
            "num_inference_steps": EDIT_NUM_STEPS,
            "guidance_scale": EDIT_GUIDANCE_SCALE,
            "true_cfg_scale": EDIT_TRUE_CFG_SCALE,
            "use_fast_mode": EDIT_USE_FAST_MODE,
            "height": EDIT_HEIGHT,
            "width": EDIT_WIDTH,
            "seed": -1,
            "negative_prompt": "",
            "output_type": EDIT_OUTPUT_TYPE,
        },
    }

    try:
        submit_resp = requests.post(
            submit_url,
            headers=HEADERS,
            json=payload,
            timeout=30,
        )
        submit_resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise ConnectionError(
            f"Cannot reach image API at {submit_url}. "
            "Check your internet connection or API URL."
        ) from e

    submit_data = submit_resp.json()
    correlation_id = submit_data.get("correlation_id") or submit_data.get("request_id")
    print(f"  [Submit] OK — correlation_id={correlation_id}")
    if not correlation_id:
        raise RuntimeError(f"No correlation_id in submit response: {submit_data}")

    result = _poll_result(poll_url, correlation_id)

    output = (
        result.get("output")
        or result.get("output_data")
        or result.get("result")
        or result.get("data")
        or {}
    )
    if isinstance(output, list):
        output = {"images": output} if output else {}

    images = (
        output.get("images")
        or output.get("image")
        or output.get("output_images")
        or output.get("urls")
        or output.get("output_image")
        or output.get("image_url")
        or []
    )
    if isinstance(images, str):
        images = [images]
    if not images and isinstance(result.get("image"), str):
        images = [result["image"]]
    if not images and isinstance(result.get("output_image"), str):
        images = [result["output_image"]]
    if not images and isinstance(result.get("url"), str):
        images = [result["url"]]

    if not images:
        print(f"  [QwenEditAPI] Raw result keys: {list(result.keys())}")
        if output:
            print(
                f"  [QwenEditAPI] Output keys: {list(output.keys()) if isinstance(output, dict) else type(output)}"
            )
        raise RuntimeError(f"No images in result. Keys: {list(result.keys())}")

    image_data = images[0]
    if isinstance(image_data, dict):
        image_data = (
            image_data.get("url")
            or image_data.get("base64")
            or image_data.get("data")
            or image_data.get("image")
            or ""
        )
    if not image_data:
        raise RuntimeError(f"First image entry empty. Result: {result}")

    saved_path = _save_output_image(image_data, operation)
    print(f"  [Done] Saved to: {saved_path}")
    return saved_path


def _get_image_dimensions(image_path: str) -> tuple[int, int]:
    """Return (width, height) of an image file."""
    with Image.open(image_path) as img:
        return img.size  # (width, height)


def _resize_to_exact(saved_path: str, target_width: int, target_height: int) -> None:
    """Resize the image at saved_path in-place to (target_width, target_height)."""
    with Image.open(saved_path) as img:
        if img.size == (target_width, target_height):
            return
        resized = img.convert("RGB").resize(
            (target_width, target_height), Image.LANCZOS
        )
        resized.save(saved_path, format="PNG")


def call_scene_edit_api(image_path: str, prompt: str) -> str:
    """
    Call the Qwen Image Edit API to apply a user-described edit to a scene image.
    The output is always resized back to the original image's exact dimensions so
    the aspect ratio is preserved regardless of what the API returns.

    Returns an absolute local file path to the edited image.
    """
    print(f"\n[QwenSceneEdit] Starting scene edit task...")
    print(f"  Image : {image_path}")
    print(f"  Prompt: {prompt[:80]}...")

    orig_width, orig_height = _get_image_dimensions(image_path)
    print(f"  Original dimensions: {orig_width}x{orig_height}")

    submit_url = QWEN_IMAGE_EDIT_BASE_URL.rstrip("/") + "/submit"
    poll_url = QWEN_IMAGE_EDIT_BASE_URL.rstrip("/") + "/task-result"

    image_b64 = image_to_base64(image_path)
    request_id = str(uuid.uuid4())

    payload = {
        "name": QWEN_IMAGE_EDIT_MODEL_NAME,
        "input_data": {
            "prompt": prompt,
            "images": image_b64,
            "request_id": request_id,
            "num_images_per_prompt": 1,
            "num_inference_steps": EDIT_NUM_STEPS,
            "guidance_scale": EDIT_GUIDANCE_SCALE,
            "true_cfg_scale": EDIT_TRUE_CFG_SCALE,
            "use_fast_mode": EDIT_USE_FAST_MODE,
            "height": orig_height,
            "width": orig_width,
            "seed": -1,
            "negative_prompt": "",
            "output_type": EDIT_OUTPUT_TYPE,
        },
    }

    try:
        submit_resp = requests.post(submit_url, headers=HEADERS, json=payload, timeout=30)
        submit_resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise ConnectionError(
            f"Cannot reach Qwen edit API at {submit_url}. "
            "Check your internet connection or API URL."
        ) from e

    submit_data = submit_resp.json()
    correlation_id = submit_data.get("correlation_id") or submit_data.get("request_id")
    print(f"  [Submit] OK — correlation_id={correlation_id}")
    if not correlation_id:
        raise RuntimeError(f"No correlation_id in submit response: {submit_data}")

    result = _poll_result(poll_url, correlation_id)

    output = (
        result.get("output")
        or result.get("output_data")
        or result.get("result")
        or result.get("data")
        or {}
    )
    if isinstance(output, list):
        output = {"images": output} if output else {}

    images = (
        output.get("images")
        or output.get("image")
        or output.get("output_images")
        or output.get("urls")
        or output.get("output_image")
        or output.get("image_url")
        or []
    )
    if isinstance(images, str):
        images = [images]
    if not images and isinstance(result.get("image"), str):
        images = [result["image"]]
    if not images and isinstance(result.get("output_image"), str):
        images = [result["output_image"]]
    if not images and isinstance(result.get("url"), str):
        images = [result["url"]]

    if not images:
        raise RuntimeError(f"No images in scene edit result. Keys: {list(result.keys())}")

    image_data = images[0]
    if isinstance(image_data, dict):
        image_data = (
            image_data.get("url")
            or image_data.get("base64")
            or image_data.get("data")
            or image_data.get("image")
            or ""
        )
    if not image_data:
        raise RuntimeError(f"First image entry empty. Result: {result}")

    saved_path = _save_output_image(image_data, "scene_edit")
    _resize_to_exact(saved_path, orig_width, orig_height)
    print(f"  [Done] Saved edited scene to: {saved_path} ({orig_width}x{orig_height})")
    return saved_path

