"""A small wrapper that gives the two LLMs of the project the same interface.

Both models are free-tier LLMs from two different providers, reached through
their OpenAI-compatible chat APIs with the official "openai" SDK:

Model A: Meta Llama 3.3 70B on Groq (free key at https://console.groq.com/keys)
Model B: Google Gemini 2.5 Flash (free key at https://aistudio.google.com/apikey)

Name, key and base URL of each model are settings, so any other
OpenAI-compatible provider can be used without changing code.

Keys and model names are read from environment variables or, when running on
Streamlit, from "st.secrets" (see .streamlit/secrets.toml.example).
Every call returns an "LLMResult" with the text, token usage, latency and an
estimated cost, which is what Q7 compares.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

# USD per million tokens (input, output). Edit if you use other models/prices.
# Both default models are used on free tiers, so the real bill is $0; these are the
# providers' paid-tier list prices, used to show what the same run would cost.
PRICES = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gemini-2.5-flash": (0.30, 2.50),
    "gpt-5-mini": (0.25, 2.00),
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
    provider: str       # "openai_compatible"
    model: str
    api_key: str | None
    base_url: str | None = None


def configured_models() -> dict[str, ModelConfig]:
    return {
        "Model A": ModelConfig(
            label="Model A",
            provider="openai_compatible",
            model=_setting("MODEL_A_NAME", "llama-3.3-70b-versatile"),
            api_key=_setting("MODEL_A_API_KEY"),
            base_url=_setting("MODEL_A_BASE_URL", "https://api.groq.com/openai/v1"),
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
    return _call_openai_compatible(cfg, system, user, max_tokens)


def extract_code(text: str, lang: str = "python") -> str:
    """Return the first fenced code block (or the whole text if there is none)."""
    import re

    m = re.search(rf"```(?:{lang})?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()
