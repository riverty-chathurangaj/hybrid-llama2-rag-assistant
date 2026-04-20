from __future__ import annotations

import json
from functools import lru_cache

import requests

from src.config import AppConfig


class ModelInferenceError(RuntimeError):
    """Raised when model inference fails in a user-actionable way."""


def _supports_cuda() -> bool:
    import torch

    return torch.cuda.is_available()


@lru_cache(maxsize=4)
def load_text_pipeline(model_name: str, max_new_tokens: int, temperature: float):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto" if _supports_cuda() else None,
        torch_dtype=torch.float16 if _supports_cuda() else torch.float32,
    )

    return pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=temperature > 0,
        repetition_penalty=1.1,
        return_full_text=False,
    )


def build_prompt(tokenizer, system_prompt: str, user_prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return (
        f"System:\n{system_prompt}\n\n"
        f"User:\n{user_prompt}\n\n"
        "Assistant:\n"
    )


def generate_with_ollama(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    config: AppConfig,
) -> str:
    try:
        with requests.post(
            f"{config.ollama_api_url}/api/generate",
            json={
                "model": model_name,
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": True,
                "options": {
                    "temperature": config.temperature,
                    "num_predict": config.max_new_tokens,
                },
            },
            timeout=(
                config.ollama_connect_timeout_seconds,
                config.ollama_read_timeout_seconds,
            ),
            stream=True,
        ) as response:
            response.raise_for_status()

            parts: list[str] = []
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue

                payload = json.loads(raw_line)
                if payload.get("error"):
                    raise ModelInferenceError(payload["error"])

                chunk = payload.get("response")
                if chunk:
                    parts.append(chunk)

                if payload.get("done"):
                    break

        text = "".join(parts).strip()
        if not text:
            raise ModelInferenceError("Ollama returned an empty response.")
        return text
    except requests.exceptions.ReadTimeout as exc:
        raise ModelInferenceError(
            "The Ollama model took too long to respond. Try a shorter prompt, reduce "
            "retrieved chunks, lower MAX_NEW_TOKENS, or increase OLLAMA_READ_TIMEOUT_SECONDS."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise ModelInferenceError(
            "Could not connect to Ollama. Make sure the Ollama server is running and "
            f"reachable at {config.ollama_api_url}."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise ModelInferenceError(f"Ollama request failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ModelInferenceError("Received an invalid streamed response from Ollama.") from exc


def generate(model_name: str, system_prompt: str, user_prompt: str, config: AppConfig) -> str:
    if config.inference_provider == "ollama":
        return generate_with_ollama(model_name, system_prompt, user_prompt, config)

    text_pipeline = load_text_pipeline(model_name, config.max_new_tokens, config.temperature)
    tokenizer = text_pipeline.tokenizer
    prompt = build_prompt(tokenizer, system_prompt, user_prompt)
    response = text_pipeline(prompt)[0]["generated_text"]
    return response.strip()
