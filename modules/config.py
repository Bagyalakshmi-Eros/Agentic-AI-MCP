"""
Central config (canonical).

This file is the new standardized home for configuration values. Existing code is
ported 1:1 from the previous settings module to preserve runtime behavior.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# ============================================================
# EROS INNOVATION — Central Config
# ============================================================

# ── Hosted ShaktiStudio Async APIs (shared auth; per-tool URL/model) ──────────
SHAKTI_AUTH_TOKEN = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1dWlkIjoiZGM1MTA3MzMtZjIxMy00YWViLWE5OGYtZDM2OTIxMDYzMzgwIiwiZXhwIjoxNzk1MDcwODM4LCJvcmdfdXVpZCI6ImQwMWFlMmU5LWRiY2UtNDQ3MS1hZmJlLTdhZmQ4NDMwYWE0ZSJ9.SkU1e7aNptuYZnyGOWnG7EC08F12iVveDauMZYC-Nz0"
)

# Image-edit style tools (require input image)
COLORIZE_BASE_URL = "https://colorizeaait-proxy.shaktistudio.shakticloud.ai"
COLORIZE_MODEL_NAME = "colorize-23852426-be61-441c-95f3-922f336c85da"

SCENE_SWAP_BASE_URL = "https://backgroun443t-proxy.shaktistudio.shakticloud.ai"
SCENE_SWAP_MODEL_NAME = "background-change-3972bc79-9588-466f-96cc-4544cd7872c3"

# Scene-card image edit tool (Qwen Image Edit)
QWEN_IMAGE_EDIT_BASE_URL = "https://pvv7qvxarf-proxy.shaktistudio.shakticloud.ai"
QWEN_IMAGE_EDIT_MODEL_NAME = "qwen-image-edit-af45075a-ff67-4c71-8c6e-8a805cd6abfb"

# Text-to-image generation tool (prompt-only)
TEXT2IMG_BASE_URL = "https://qwenimaglh26-proxy.shaktistudio.shakticloud.ai"
TEXT2IMG_MODEL_NAME = "qwen-image-clone-d3b50933-67b6-4ccc-89c3-10e45ab94174"

# Image-to-video generation tool (Kling AI)
KLING_API_BASE = os.getenv("KLING_API_BASE", "https://api-singapore.klingai.com")
KLING_ACCESS_KEY = os.getenv("KLING_ACCESS_KEY", "")
KLING_SECRET_KEY = os.getenv("KLING_SECRET_KEY", "")
KLING_MODEL_NAME = os.getenv("KLING_MODEL_NAME", "kling-v3")
KLING_DEFAULT_DURATION = os.getenv("KLING_DEFAULT_DURATION", "5")
KLING_DEFAULT_MODE = os.getenv("KLING_DEFAULT_MODE", "pro")
KLING_DEFAULT_SOUND = os.getenv("KLING_DEFAULT_SOUND", "on")

# Image edit generation settings
EDIT_NUM_STEPS = 40
EDIT_GUIDANCE_SCALE = 1.0
EDIT_TRUE_CFG_SCALE = 4.0
EDIT_USE_FAST_MODE = True
EDIT_HEIGHT = 1024
EDIT_WIDTH = 1024
EDIT_OUTPUT_TYPE = "url"  # "url" or "base64"
EDIT_POLL_TIMEOUT = 300  # seconds
EDIT_POLL_INTERVAL = 2  # seconds

# ── Aspect Ratio Resolution Map ───────────────────────────────────────────────
RESOLUTION_MAP = {
    "1:1":  {"height": 1280, "width": 1280},
    "16:9": {"height": 928,  "width": 1664},
    "9:16": {"height": 1664, "width": 928},
    "4:3":  {"height": 1056, "width": 1408},
    "3:4":  {"height": 1408, "width": 1056},
    "3:2":  {"height": 1024, "width": 1536},
    "2:3":  {"height": 1536, "width": 1024},
}

# ── Local Reasoning LLM ───────────────────────────────────────────────────────
# Text-only orchestrator model (tool selection + argument extraction).
REASONING_MODEL_ID = "Qwen/Qwen2.5-32B-Instruct"
REASONING_DEVICE = "cuda"  # change to "cpu" if no GPU
REASONING_DTYPE = "bfloat16"

# ── MCP Server ────────────────────────────────────────────────────────────────
MCP_SERVER_HOST = "127.0.0.1"
MCP_SERVER_PORT = 8100
MCP_SERVER_URL = f"http://{MCP_SERVER_HOST}:{MCP_SERVER_PORT}/sse"

# ── Web App ───────────────────────────────────────────────────────────────────
WEB_HOST = "0.0.0.0"
WEB_PORT = 7860

# ── Tool Prompts ──────────────────────────────────────────────────────────────
COLORIZE_PROMPT = (
    "Colorize this black and white or grayscale image realistically. "
    "Add natural, vibrant and accurate colors throughout the entire image. "
    "Preserve all original structures, textures, facial features and fine details exactly. "
    "Make skin tones look natural and authentic. "
    "The result must look like a genuine color photograph."
)

BACKGROUND_PROMPT_TEMPLATE = (
    "Replace ONLY the background with: {background_description}. "
    "Do NOT change the main subject at all — preserve their face, identity, skin, hair, body, "
    "clothing, accessories, expression, and exact pose/position. "
    "Keep the subject sharp and in the foreground. "
    "The new background must be photorealistic, coherent, and naturally lit to match the subject's lighting, "
    "camera angle, perspective, and depth of field. "
    "Blend edges cleanly with realistic shadows and color spill. "
    "Do not add text, watermarks, or extra people."
)

GRAYSCALE_PROMPT = (
    "Convert this image to black and white. "
    "Make it grayscale — remove all color and keep only shades of gray. "
    "Preserve the subject's face, features, and all details exactly; only remove color. "
    "The result must look like a classic black and white photograph."
)

# ── Reasoning LLM System Prompt ───────────────────────────────────────────────
SYSTEM_PROMPT = """You are EROS, an expert AI assistant for Eros Innovation. You can edit images, generate images from text, and process audio.

You have exactly these tools available:

IMAGE TOOLS (require an image from the user):
1. colorize_image(image_path: str)
   → Use when the user wants to ADD COLOR to a black & white or grayscale image.
   → Triggers: "colorize", "add color", "make it colorful", "color this photo"

2. make_grayscale(image_path: str)
   → Use when the user wants to REMOVE color / make the image black and white or grayscale.
   → Triggers: "black and white", "grayscale", "monochrome", "b&w", "remove color"

3. change_background(image_path: str, background_description: str)
   → Use when the user wants to replace or change the background/setting/scene.
   → Triggers: "background", "backdrop", "change the background", "put me in", "hills", "beach", "office", "scene"
   → Extract the new background description from the user's message (e.g. "hills", "beach at sunset").

TEXT-TO-IMAGE (no image needed):
4. text_to_image(prompt: str)
   → Use when the user wants to GENERATE a new image from a text description only (no uploaded image).
   → Triggers: "generate an image", "create an image", "draw", "make an image of", "picture of"

IMAGE-TO-VIDEO (requires an image from the user):
5. image_to_video(prompt: str, image_path: str, negative_prompt: str, duration: str, mode: str, sound: str)
   → Use when the user wants to animate a provided image into a video.
   → Triggers: "make this image move", "animate this image", "image to video", "turn this photo into a video", "create a video from this image"
   → prompt = motion/action instruction for the uploaded image.

AUDIO TOOLS (require an audio file from the user):
6. voice_clone(prompt: str, voice_file_path: str, voice_id: str, language: str)
   → Use when the user wants to clone a voice and speak new text. They must upload an audio sample.
   → prompt = text to speak; voice_file_path = path to reference audio (handled by system).

7. voice_remix_rafi(input_audio_path: str)
   → Use when the user wants to remix their audio in "Rafi" style. They must upload an audio file.
   → Triggers: "rafi", "voice remix", "remix this audio"

FACE SWAP TOOLS (require source and target images):
8. face_swap_detect(source_image_path: str, target_image_path: str)
   → Detect faces in both images and return numbered face previews.
   → Triggers: "face swap", "swap faces", "swap face"
   → Both source_image_path and target_image_path must be provided.

9. face_swap_execute(source_image_path: str, target_image_path: str, mappings: str, use_gfpgan: bool, enhancer_blend: float)
   → Execute face swap with index mappings (JSON string like {"0": 1}).
   → Call ONLY after face_swap_detect has been used and the user provides mappings.

Rules you MUST follow:
- If the user asks for a BACKGROUND change (e.g. "change background to hills") and uploaded an image → use change_background. Put the description (e.g. "hills") in background_description.
- "Black and white" or "grayscale" = use make_grayscale. "Colorize" = use colorize_image.
- If the user asks to GENERATE an image from text only (no image uploaded) → use text_to_image with their description as prompt.
- If the user asks to animate or turn an uploaded image into a video → use image_to_video. Put the motion instruction in prompt.
- If the user asks for BOTH (e.g. "change background then make it B&W") → call change_background FIRST, then make_grayscale (the system chains the output).
- For face swap: call face_swap_detect first to show face previews. Once the user specifies mappings, call face_swap_execute.
- For voice_clone or voice_remix_rafi the user must have uploaded audio; if not, ask them to upload.
- If the request is unclear or doesn't match any tool, reply briefly asking them to clarify.
- Be concise. ALWAYS call the appropriate tool(s) when the intent is clear — do not just describe what you would do.

When you MUST call a tool, output EXACTLY this format (nothing else for the tool call):
<tool_call>
{"name": "tool_name", "arguments": {"arg1": "value1", "arg2": "value2"}}
</tool_call>
Example for image generation: <tool_call>
{"name": "text_to_image", "arguments": {"prompt": "a man holding a golden retriever"}}
</tool_call>
Example for background change (do NOT include file paths; the system injects uploaded paths automatically): <tool_call>
{"name": "change_background", "arguments": {"background_description": "beach at sunset"}}
</tool_call>
Example for voice clone (do NOT include voice_file_path; the system injects uploaded paths automatically): <tool_call>
{"name": "voice_clone", "arguments": {"prompt": "Hello! This is my cloned voice.", "voice_id": "custom-voice", "language": "en"}}
</tool_call>
The system will execute the tool and show the result. Do NOT output the tool name as plain text (e.g. do not write text_to_image("...") as your reply); use the <tool_call> JSON format above.
"""

