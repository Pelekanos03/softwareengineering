"""A small wrapper that gives the two LLMs of the project the same interface.

Model A: Claude, through the official Anthropic SDK.
Model B: any OpenAI-compatible chat API (OpenAI, Google Gemini, Groq, ...)
         through the official ``openai`` SDK and a configurable base URL.

Keys and model names are read from environment variables or, when running on
Streamlit, from ``st.secrets`` (see ``.streamlit/secrets.toml.example``).
Every call returns an ``LLMResult`` with the text, token usage, latency and an
estimated cost, which is what Q7 compares.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

# USD per million tokens (input, output). Edit if you use other models/prices.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-5-mini": (0.25, 2.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def _setting(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        return st.secrets.get(name, default)
    except Exception:
        return default


@dataclass
class LLMResult:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        p_in, p_out = PRICES.get(self.model, (0.0, 0.0))
        return (self.input_tokens * p_in + self.output_tokens * p_out) / 1_000_000

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class ModelConfig:
    label: str          # "Model A" / "Model B"
    provider: str       # "anthropic" | "openai_compatible"
    model: str
    api_key: str | None
    base_url: str | None = None
    effort: str = "low"  # Anthropic only


def configured_models() -> dict[str, ModelConfig]:
    return {
        "Model A": ModelConfig(
            label="Model A",
            provider="anthropic",
            model=_setting("MODEL_A_NAME", "claude-opus-5-5"),
            api_key=_setting("ANTHROPIC_API_KEY"),
            effort=_setting("MODEL_A_EFFORT", "low"),
        ),
        "Model B": ModelConfig(
            label="Model B",
            provider="openai_compatible",
            model=_setting("MODEL_B_NAME", "gemini-2.5-flash"),
            api_key=_setting("MODEL_B_API_KEY"),
            base_url=_setting(
                "MODEL_B_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
        ),
    }


def available_models() -> dict[str, ModelConfig]:
    return {k: v for k, v in configured_models().items() if v.api_key}


def _call_anthropic(cfg: ModelConfig, system: str, user: str, max_tokens: int) -> LLMResult:
    import anthropic

    client = anthropic.Anthropic(api_key=cfg.api_key)
    start = time.perf_counter()
    try:
        response = client.beta.messages.create(
            model=cfg.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": cfg.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.APIStatusError as e:
        return LLMResult("", cfg.model, cfg.provider, latency_s=time.perf_counter() - start,
                         error=f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError as e:
        return LLMResult("", cfg.model, cfg.provider, latency_s=time.perf_counter() - start,
                         error=f"Connection error: {e}")
    latency = time.perf_counter() - start
    if response.stop_reason == "refusal":
        return LLMResult("", cfg.model, cfg.provider, latency_s=latency, error="Model refused")
    text = "".join(b.text for b in response.content if b.type == "text")
    return LLMResult(
        text, cfg.model, cfg.provider,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        latency_s=latency,
        extra={"stop_reason": response.stop_reason},
    )


def _call_openai_compatible(cfg: ModelConfig, system: str, user: str,
                            max_tokens: int) -> LLMResult:
    import openai

    client = openai.OpenAI(api_key=cfg.api_key, base_url=cfg.base_url)
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=cfg.model,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
    except openai.APIStatusError as e:
        return LLMResult("", cfg.model, cfg.provider, latency_s=time.perf_counter() - start,
                         error=f"API error {e.status_code}: {e.message}")
    except openai.APIConnectionError as e:
        return LLMResult("", cfg.model, cfg.provider, latency_s=time.perf_counter() - start,
                         error=f"Connection error: {e}")
    latency = time.perf_counter() - start
    usage = response.usage
    return LLMResult(
        response.choices[0].message.content or "", cfg.model, cfg.provider,
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        latency_s=latency,
    )


def complete(cfg: ModelConfig, system: str, user: str, max_tokens: int = 8000) -> LLMResult:
    if not cfg.api_key:
        return LLMResult("", cfg.model, cfg.provider, error=f"No API key set for {cfg.label}")
    if cfg.provider == "anthropic":
        return _call_anthropic(cfg, system, user, max_tokens)
    return _call_openai_compatible(cfg, system, user, max_tokens)


def extract_code(text: str, lang: str = "python") -> str:
    """Return the first fenced code block (or the whole text if there is none)."""
    import re

    m = re.search(rf"```(?:{lang})?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()
