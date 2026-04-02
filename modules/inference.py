from __future__ import annotations

import threading
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from modules.config import REASONING_DTYPE, REASONING_MODEL_ID
from modules.tools import parse_qwen_response


_dtype_map = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_torch_dtype = _dtype_map.get(REASONING_DTYPE, torch.bfloat16)

_reasoning_model = None
_reasoning_tokenizer = None

# Serialise all inference calls — PyTorch/accelerate device_map="auto" is not
# thread-safe; concurrent calls from ThreadPoolExecutor cause the
# "Tensor on device cuda:0 is not on the expected device meta!" crash.
_inference_lock = threading.Lock()


def get_reasoning_components():
    global _reasoning_model, _reasoning_tokenizer
    if _reasoning_model is not None and _reasoning_tokenizer is not None:
        return _reasoning_model, _reasoning_tokenizer

    print(f"[Agent] Loading reasoning model: {REASONING_MODEL_ID} ...")
    _reasoning_model = AutoModelForCausalLM.from_pretrained(
        REASONING_MODEL_ID,
        torch_dtype=_torch_dtype,
        device_map="auto",
    )
    _reasoning_model.eval()
    _reasoning_tokenizer = AutoTokenizer.from_pretrained(REASONING_MODEL_ID, use_fast=True)
    print("[Agent] Reasoning model loaded ✅")
    return _reasoning_model, _reasoning_tokenizer


def run_qwen_inference(messages: list, tools: list, max_new_tokens: int = 512) -> dict:
    reasoning_model, reasoning_tokenizer = get_reasoning_components()

    with _inference_lock:
        text_prompt = reasoning_tokenizer.apply_chat_template(
            messages,
            tools=tools if tools else None,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = reasoning_tokenizer(
            text_prompt,
            return_tensors="pt",
        ).to(reasoning_model.device)

        with torch.no_grad():
            output_ids = reasoning_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        new_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_response = reasoning_tokenizer.decode(new_ids, skip_special_tokens=False)

    return parse_qwen_response(raw_response)

