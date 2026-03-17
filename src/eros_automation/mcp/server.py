"""
MCP Server (FastMCP) exposing image + audio tools.

Ported from `Bagya/mcp_server/server.py` with package imports and output paths
normalized under project-level `data/outputs/`.
"""

import base64
import os
import time
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import parselmouth
import requests
import soundfile as sf
import tritonclient.http as httpclient
from tritonclient.http import InferInput, InferRequestedOutput

from fastmcp import FastMCP

from eros_automation.config.settings import (
    BACKGROUND_PROMPT_TEMPLATE,
    COLORIZE_PROMPT,
    GRAYSCALE_PROMPT,
    MCP_SERVER_HOST,
    MCP_SERVER_PORT,
)
from eros_automation.services.qwen_api_client import call_image_edit_api


def _project_root() -> Path:
    # .../Eros Automation/src/eros_automation/mcp/server.py -> root is parents[3]
    return Path(__file__).resolve().parents[3]


OUTPUT_DIR = _project_root() / "data" / "outputs"


def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


mcp = FastMCP(name="eros-image-editing-server")


def _error_dict(message: str) -> dict:
    return {"success": False, "output_path": None, "error": message}


@mcp.tool()
def colorize_image(image_path: str) -> dict:
    print("\n[MCP Tool] colorize_image called")
    print(f"  image_path = {image_path}")
    try:
        output_path = call_image_edit_api(
            image_path=image_path,
            prompt=COLORIZE_PROMPT,
            operation="colorize",
        )
        return {"success": True, "output_path": output_path, "error": None}
    except Exception as e:
        print(f"  [ERROR] colorize_image failed: {e}")
        return _error_dict(str(e))


@mcp.tool()
def make_grayscale(image_path: str) -> dict:
    print("\n[MCP Tool] make_grayscale called")
    print(f"  image_path = {image_path}")
    try:
        output_path = call_image_edit_api(
            image_path=image_path,
            prompt=GRAYSCALE_PROMPT,
            operation="grayscale",
        )
        return {"success": True, "output_path": output_path, "error": None}
    except Exception as e:
        print(f"  [ERROR] make_grayscale failed: {e}")
        return _error_dict(str(e))


@mcp.tool()
def change_background(image_path: str, background_description: str) -> dict:
    print("\n[MCP Tool] change_background called")
    print(f"  image_path             = {image_path}")
    print(f"  background_description = {background_description}")

    prompt = BACKGROUND_PROMPT_TEMPLATE.format(
        background_description=background_description
    )
    try:
        output_path = call_image_edit_api(
            image_path=image_path,
            prompt=prompt,
            operation="background",
        )
        return {
            "success": True,
            "output_path": output_path,
            "background_description": background_description,
            "error": None,
        }
    except Exception as e:
        print(f"  [ERROR] change_background failed: {e}")
        return {
            "success": False,
            "output_path": None,
            "background_description": background_description,
            "error": str(e),
        }


# ── Tool 4: Text → Image (prompt-only) ────────────────────────────────────────

TEXT2IMG_SUBMIT_URL = "https://qwenimaglh26-proxy.shaktistudio.shakticloud.ai/submit"
TEXT2IMG_BASE_URL = "https://qwenimaglh26-proxy.shaktistudio.shakticloud.ai/task-result"
TEXT2IMG_AUTH_TOKEN = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJ1dWlkIjoiYTJmN2I0NDMtMmU0Ny00OGVkLTkzZDQtMzM4MjZhNjk5NzBiIiwiZXhwIjoxNzczODMxNDQwLCJvcmdfdXVpZCI6ImRhYjYwNmIyLThhMmQtNGI2OC04MTBhLWUxMjFjNTdmMmU4MCJ9."
    "BG0C2DhewdlCKCsYycWzZP8nkzqnmHRj9G1k7TLDwiQ"
)
TEXT2IMG_NAME = "qwen-image-clone-d3b50933-67b6-4ccc-89c3-10e45ab94174"


def _poll_text2img_result(
    request_id: str, headers: dict, timeout_sec: int = 300, poll_interval: int = 2
) -> dict:
    start = time.time()
    while True:
        resp = requests.get(
            TEXT2IMG_BASE_URL,
            headers=headers,
            params={"request_id": request_id},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        status = data.get("status")
        print("[text_to_image] Status:", status)

        if status == "SUCCESS":
            return data
        if status in ("CLIENT_FAILURE", "SERVER_FAILURE"):
            raise RuntimeError(f"Text-to-image task failed with status: {status}")
        if status is None:
            raise ValueError(f"Invalid response format: {data}")

        if time.time() - start > timeout_sec:
            raise TimeoutError("Text-to-image polling timed out")
        time.sleep(poll_interval)


@mcp.tool()
def text_to_image(prompt: str) -> dict:
    print("\n[MCP Tool] text_to_image called")
    print(f"  prompt = {prompt!r}")

    if not prompt:
        return _error_dict("Prompt is required")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {TEXT2IMG_AUTH_TOKEN}",
    }

    input_data = {
        "prompt": prompt,
        "negative_prompt": "",
        "seed": -1,
        "num_inference_steps": 40,
        "guidance_scale": 1,
        "num_images_per_prompt": 2,
        "height": 1024,
        "width": 1024,
        "use_turbo": True,
        "output_type": "url",
    }
    payload = {"name": TEXT2IMG_NAME, "input_data": input_data}

    try:
        submit_resp = requests.post(
            TEXT2IMG_SUBMIT_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )
        submit_resp.raise_for_status()
        submit_data = submit_resp.json()

        correlation_id = submit_data.get("correlation_id")
        if not correlation_id:
            return _error_dict(
                f"Missing correlation_id in submit response: {submit_data}"
            )

        print("[text_to_image] Tracking request_id:", correlation_id)
        result = _poll_text2img_result(correlation_id, headers=headers)

        url: Optional[str] = None
        if isinstance(result, dict):
            url = result.get("url") or result.get("image_url")
            if not url:
                outputs = result.get("output") or result.get("data") or result.get("result")
                if isinstance(outputs, list) and outputs:
                    first = outputs[0]
                    if isinstance(first, str):
                        url = first
                    elif isinstance(first, dict):
                        url = first.get("url") or first.get("image_url")
                elif isinstance(outputs, dict):
                    images = outputs.get("images")
                    if isinstance(images, list) and images:
                        first = images[0]
                        if isinstance(first, str):
                            url = first
        if not url:
            return _error_dict(f"Could not find image URL in result: {result}")

        resp_img = requests.get(url, timeout=60)
        resp_img.raise_for_status()

        _ensure_output_dir()
        out_path = OUTPUT_DIR / f"text2image_{int(time.time())}.jpg"
        out_path.write_bytes(resp_img.content)

        return {"success": True, "output_path": str(out_path.resolve()), "error": None}
    except Exception as e:
        print(f"  [ERROR] text_to_image failed: {e}")
        return _error_dict(str(e))


# ── Tool 5: Voice Cloning TTS ─────────────────────────────────────────────────

VOICECLONE_API_BASE_URL = "https://http.gp3leworva.shaktistudio.shakticloud.ai"
VOICECLONE_API_TOKEN = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJ1dWlkIjoiZGM1MTA3MzMtZjIxMy00YWViLWE5OGYtZDM2OTIxMDYzMzgwIiwiZXhwIjoxNzk1MDcwODM4LCJvcmdfdXVpZCI6ImQwMWFlMmU5LWRiY2UtNDQ3MS1hZmJlLTdhZmQ4NDMwYWE0ZSJ9."
    "SkU1e7aNptuYZnyGOWnG7EC08F12iVveDauMZYC-Nz0"
)
VOICECLONE_SAMPLE_RATE = 24000


@mcp.tool()
def voice_clone(
    prompt: str,
    voice_file_path: str,
    voice_id: str = "custom-voice",
    language: str = "en",
) -> dict:
    print("\n[MCP Tool] voice_clone called")
    print(f"  prompt           = {prompt!r}")
    print(f"  voice_file_path  = {voice_file_path}")
    print(f"  voice_id         = {voice_id}")

    if not os.path.isfile(voice_file_path):
        return _error_dict(f"Voice file not found: {voice_file_path}")

    try:
        with open(voice_file_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode()

        headers = {
            "Authorization": f"Bearer {VOICECLONE_API_TOKEN}",
            "Content-Type": "application/json",
        }
        payload = {
            "prompt": prompt,
            "language": language,
            "max_tokens": 1000,
            "temperature": 0.8,
            "top_p": 1.0,
            "repetition_penalty": 1.2,
            "min_p": 0.05,
            "audio": audio_b64,
            "voice": voice_id,
        }

        resp = requests.post(
            f"{VOICECLONE_API_BASE_URL}/tts",
            json=payload,
            headers=headers,
            timeout=120,
        )
        resp.raise_for_status()

        if "application/json" in resp.headers.get("Content-Type", ""):
            return _error_dict(str(resp.json()))

        data = np.frombuffer(resp.content, dtype=np.float32)

        _ensure_output_dir()
        out_path = OUTPUT_DIR / f"voice_clone_{int(time.time())}.wav"
        sf.write(str(out_path), data, VOICECLONE_SAMPLE_RATE)

        return {"success": True, "output_path": str(out_path.resolve()), "error": None}
    except Exception as e:
        print(f"  [ERROR] voice_clone failed: {e}")
        return _error_dict(str(e))


# ── Tool 6: Voice Remix (Rafi-style) ──────────────────────────────────────────

TRITON_URL = "http.rvctriton2c0j.shaktistudio.shakticloud.ai"
RVC_SID = 0

SR_SPLEETER = 44100
SR_HUBERT = 16000
SR_RVC = 40000


def _compute_f0(audio_16k: np.ndarray, target_len: int):
    f0_min, f0_max = 50.0, 1100.0
    f0_mel_min = 1127 * np.log(1 + f0_min / 700)
    f0_mel_max = 1127 * np.log(1 + f0_max / 700)

    f0_raw = np.array(
        parselmouth.Sound(audio_16k.astype(np.float64), sampling_frequency=SR_HUBERT)
        .to_pitch_ac(
            time_step=160 / SR_HUBERT,
            voicing_threshold=0.6,
            pitch_floor=f0_min,
            pitch_ceiling=f0_max,
        )
        .selected_array["frequency"],
        dtype=np.float64,
    )
    f0_raw = np.pad(f0_raw, (0, max(0, target_len - len(f0_raw))), mode="edge")[
        :target_len
    ]

    f0_mel = 1127 * np.log(1 + np.maximum(f0_raw, 1e-6) / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (
        f0_mel_max - f0_mel_min
    ) + 1
    f0_mel = np.clip(f0_mel, 1, 255)
    return (
        np.rint(f0_mel).astype(np.int64).reshape(1, -1),
        f0_raw.astype(np.float32).reshape(1, -1),
    )


def _run_spleeter(client: httpclient.InferenceServerClient, audio: np.ndarray):
    audio_in = InferInput("audio", [1, len(audio)], "FP32")
    audio_in.set_data_from_numpy(audio.reshape(1, -1))
    sr_in = InferInput("sample_rate", [1, 1], "INT64")
    sr_in.set_data_from_numpy(np.array([[SR_SPLEETER]], dtype=np.int64))
    result = client.infer(
        "spleeter",
        [audio_in, sr_in],
        outputs=[
            InferRequestedOutput("vocals"),
            InferRequestedOutput("accompaniment"),
        ],
    )
    return result.as_numpy("vocals").flatten(), result.as_numpy("accompaniment").flatten()


def _run_hubert(client: httpclient.InferenceServerClient, audio_16k: np.ndarray):
    source = audio_16k.astype(np.float32).reshape(1, -1)
    audio_in = InferInput("source", list(source.shape), "FP32")
    audio_in.set_data_from_numpy(source)
    mask_in = InferInput("padding_mask", list(source.shape), "BOOL")
    mask_in.set_data_from_numpy(np.zeros(source.shape, dtype=np.bool_))
    features = client.infer(
        "hubert",
        [audio_in, mask_in],
        outputs=[InferRequestedOutput("features")],
    ).as_numpy("features")
    if features.ndim == 2:
        features = features.reshape(1, features.shape[1] // 768, 768)
    return np.repeat(features, 2, axis=1)


def _run_rvc(
    client: httpclient.InferenceServerClient,
    feats: np.ndarray,
    pitch: np.ndarray,
    pitchf: np.ndarray,
):
    if feats.ndim == 2:
        feats = feats[np.newaxis]
    seq_len = feats.shape[1]
    pitch = pitch.astype(np.int64)[:, :seq_len]
    pitchf = pitchf.astype(np.float32)[:, :seq_len]
    inputs = [
        InferInput("phone", list(feats.shape), "FP32"),
        InferInput("phone_lengths", [1, 1], "INT64"),
        InferInput("pitch", list(pitch.shape), "INT64"),
        InferInput("pitchf", list(pitchf.shape), "FP32"),
        InferInput("sid", [1, 1], "INT64"),
    ]
    inputs[0].set_data_from_numpy(feats.astype(np.float32))
    inputs[1].set_data_from_numpy(np.array([[seq_len]], dtype=np.int64))
    inputs[2].set_data_from_numpy(pitch)
    inputs[3].set_data_from_numpy(pitchf)
    inputs[4].set_data_from_numpy(np.array([[RVC_SID]], dtype=np.int64))
    return (
        client.infer("rvc", inputs, outputs=[InferRequestedOutput("audio")])
        .as_numpy("audio")
        .ravel()
    )


@mcp.tool()
def voice_remix_rafi(input_audio_path: str) -> dict:
    print("\n[MCP Tool] voice_remix_rafi called")
    print(f"  input_audio_path = {input_audio_path}")

    if not os.path.isfile(input_audio_path):
        return _error_dict(f"Input audio not found: {input_audio_path}")

    try:
        client = httpclient.InferenceServerClient(url=TRITON_URL, ssl=True, verbose=False)

        audio, orig_sr = librosa.load(input_audio_path, sr=None, mono=True)

        vocals, accomp = _run_spleeter(
            client,
            librosa.resample(audio, orig_sr=orig_sr, target_sr=SR_SPLEETER).astype(
                np.float32
            ),
        )

        audio_16k = librosa.resample(
            vocals.astype(np.float64),
            orig_sr=SR_SPLEETER,
            target_sr=SR_HUBERT,
        ).astype(np.float32)

        feats = _run_hubert(client, audio_16k)
        pitch, pitchf = _compute_f0(audio_16k, feats.shape[1])
        rvc_audio = _run_rvc(client, feats, pitch, pitchf)

        accomp_resampled = librosa.resample(accomp, orig_sr=SR_SPLEETER, target_sr=SR_RVC)
        max_len = max(len(rvc_audio), len(accomp_resampled))
        mixed = np.pad(rvc_audio, (0, max_len - len(rvc_audio))) + np.pad(
            accomp_resampled, (0, max_len - len(accomp_resampled))
        )
        peak = np.abs(mixed).max()
        if peak > 0.95:
            mixed *= 0.95 / peak

        _ensure_output_dir()
        base = os.path.splitext(os.path.basename(input_audio_path))[0]
        out_path = OUTPUT_DIR / f"{base}_final_mixed.wav"
        sf.write(str(out_path), mixed.astype(np.float32), SR_RVC)

        return {"success": True, "output_path": str(out_path.resolve()), "error": None}
    except Exception as e:
        print(f"  [ERROR] voice_remix_rafi failed: {e}")
        return _error_dict(str(e))


def main() -> None:
    print(f"\n{'='*55}")
    print("  EROS Innovation — MCP Server")
    print(
        "  Tools : colorize_image, make_grayscale, change_background, "
        "text_to_image, voice_clone, voice_remix_rafi"
    )
    print(f"  URL   : http://{MCP_SERVER_HOST}:{MCP_SERVER_PORT}/sse")
    print(f"{'='*55}\n")

    mcp.run(
        transport="sse",
        host=MCP_SERVER_HOST,
        port=MCP_SERVER_PORT,
    )


if __name__ == "__main__":
    main()

