from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Any


DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"


@dataclass(frozen=True)
class ModelRoute:
    role: str
    env_key: str
    model_env: str
    default_model: str
    temperature: float
    max_tokens: int
    reasoning: bool = False


MODEL_ROUTES = {
    "deep_reasoner": ModelRoute(
        role="deep_reasoner",
        env_key="NVIDIA_NEMOTRON_3_SUPER_API_KEY",
        model_env="NVIDIA_NEMOTRON_3_SUPER_MODEL",
        default_model="nvidia/nemotron-3-super-120b-a12b",
        temperature=0.35,
        max_tokens=1200,
        reasoning=True,
    ),
    "audit_writer": ModelRoute(
        role="audit_writer",
        env_key="NVIDIA_NEMOTRON_49B_API_KEY",
        model_env="NVIDIA_NEMOTRON_49B_MODEL",
        default_model="nvidia/llama-3.3-nemotron-super-49b-v1.5",
        temperature=0.45,
        max_tokens=1600,
    ),
    "fast_scout": ModelRoute(
        role="fast_scout",
        env_key="NVIDIA_NEMOTRON_NANO_API_KEY",
        model_env="NVIDIA_NEMOTRON_NANO_MODEL",
        default_model="nvidia/llama-3.1-nemotron-nano-8b-v1",
        temperature=0.25,
        max_tokens=900,
    ),
    "safety_guard": ModelRoute(
        role="safety_guard",
        env_key="NVIDIA_NEMOTRON_SAFETY_API_KEY",
        model_env="NVIDIA_NEMOTRON_SAFETY_MODEL",
        default_model="nvidia/llama-3.1-nemotron-safety-guard-8b-v3",
        temperature=0.0,
        max_tokens=700,
    ),
}


def llm_status() -> dict[str, Any]:
    routes = {}
    for key, route in MODEL_ROUTES.items():
        routes[key] = {
            "model": os.getenv(route.model_env, route.default_model),
            "api_key_set": bool(os.getenv(route.env_key)),
            "env_key": route.env_key,
        }
    return {
        "base_url": os.getenv("NVIDIA_API_BASE_URL", DEFAULT_BASE_URL),
        "routes": routes,
        "ready": any(route["api_key_set"] for route in routes.values()),
    }


class NvidiaLLMClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("NVIDIA_API_BASE_URL", DEFAULT_BASE_URL)

    def is_available(self, route_key: str) -> bool:
        route = MODEL_ROUTES[route_key]
        return bool(os.getenv(route.env_key))

    def complete_json(
        self,
        route_key: str,
        system_prompt: str,
        user_prompt: str,
        fallback: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.is_available(route_key):
            return fallback, {
                "used": False,
                "route": route_key,
                "error": f"Missing {MODEL_ROUTES[route_key].env_key}",
            }

        route = MODEL_ROUTES[route_key]
        try:
            timeout = float(os.getenv("NVIDIA_LLM_TIMEOUT_SECONDS", "18"))
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(self.complete_text, route_key, system_prompt, user_prompt)
            try:
                text, meta = future.result(timeout=timeout)
            except TimeoutError:
                future.cancel()
                return fallback, {
                    "used": False,
                    "route": route_key,
                    "error": f"Timed out after {timeout:.0f}s",
                }
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
            parsed = _parse_json_object(text)
            if parsed is None:
                parsed = fallback | {"llm_raw": text[:1200]}
                meta["parse_warning"] = "Model response was not valid JSON; using deterministic fallback fields."
            return parsed, meta
        except Exception as exc:
            return fallback, {"used": False, "route": route_key, "error": str(exc)}

    def complete_text(
        self,
        route_key: str,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, dict[str, Any]]:
        route = MODEL_ROUTES[route_key]
        api_key = os.getenv(route.env_key)
        if not api_key:
            raise RuntimeError(f"Missing {route.env_key}")

        from openai import OpenAI

        timeout = float(os.getenv("NVIDIA_LLM_TIMEOUT_SECONDS", "18"))
        client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=timeout)
        extra_body = {}
        if route.reasoning:
            extra_body = {
                "reasoning_budget": int(os.getenv("NVIDIA_REASONING_BUDGET", "4096")),
                "chat_template_kwargs": {"enable_thinking": True},
            }

        completion = client.chat.completions.create(
            model=os.getenv(route.model_env, route.default_model),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=route.temperature,
            top_p=0.95,
            max_tokens=route.max_tokens,
            stream=False,
            extra_body=extra_body or None,
        )
        message = completion.choices[0].message
        content = message.content or ""
        return content, {
            "used": True,
            "route": route_key,
            "model": os.getenv(route.model_env, route.default_model),
        }


def _parse_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None
