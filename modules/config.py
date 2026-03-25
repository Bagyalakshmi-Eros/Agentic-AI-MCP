"""
Central config (canonical).

This file is the new standardized home for configuration values. Existing code is
ported 1:1 from the previous settings module to preserve runtime behavior.
"""

# ============================================================
# EROS INNOVATION — Central Config
# ============================================================

# ── Hosted Qwen Image Edit API ────────────────────────────────────────────────
QWEN_EDIT_API_URL = "https://pvv7qvxarf-proxy.shaktistudio.shakticloud.ai/submit"
QWEN_EDIT_POLL_URL = "https://pvv7qvxarf-proxy.shaktistudio.shakticloud.ai/task-result"
QWEN_EDIT_AUTH = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1dWlkIjoiYTJmN2I0NDMtMmU0Ny00OGVkLTkzZDQtMzM4MjZhNjk5NzBiIiwiZXhwIjoxNzc1MDQ5MjM4LCJvcmdfdXVpZCI6ImRhYjYwNmIyLThhMmQtNGI2OC04MTBhLWUxMjFjNTdmMmU4MCJ9.eUJ_zmwOM9YzVr2mzgoOBSh3f4luaaS37EqeIMM-5Iw"
)
QWEN_EDIT_MODEL_NAME = "qwen-image-edit-af45075a-ff67-4c71-8c6e-8a805cd6abfb"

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

AUDIO TOOLS (require an audio file from the user):
5. voice_clone(prompt: str, voice_file_path: str, voice_id: str, language: str)
   → Use when the user wants to clone a voice and speak new text. They must upload an audio sample.
   → prompt = text to speak; voice_file_path = path to reference audio (handled by system).

6. voice_remix_rafi(input_audio_path: str)
   → Use when the user wants to remix their audio in "Rafi" style. They must upload an audio file.
   → Triggers: "rafi", "voice remix", "remix this audio"

Rules you MUST follow:
- If the user asks for a BACKGROUND change (e.g. "change background to hills") and uploaded an image → use change_background. Put the description (e.g. "hills") in background_description.
- "Black and white" or "grayscale" = use make_grayscale. "Colorize" = use colorize_image.
- If the user asks to GENERATE an image from text only (no image uploaded) → use text_to_image with their description as prompt.
- If the user asks for BOTH (e.g. "change background then make it B&W") → call change_background FIRST, then make_grayscale (the system chains the output).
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

