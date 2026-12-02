"""A small wrapper that gives the two LLMs of the project the same interface.

Both models are free-tier LLMs from two different providers, reached through
their OpenAI-compatible chat APIs with the official "openai" SDK:

Model A: OpenAI gpt-oss-120b (open-weight) on Groq (free key at https://console.groq.com/keys)
Model B: Google Gemini 2.5 Flash (free key at https://aistudio.google.com/apikey)

Name, key and base URL of each model are settings, so any other
OpenAI-compatible provider can be used without changing code.

Keys and model names are read from environment variables, from a ".env" file in
the project root (see .env.example) or, when running on Streamlit, from
"st.secrets" (see .streamlit/secrets.toml.example).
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
    "openai/gpt-oss-120b": (0.15, 0.60),
    "gemini-2.5-flash": (0.30, 2.50),
    "gpt-5-mini": (0.25, 2.00),
}


_ENV_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


def _load_env_file(path: str = _ENV_FILE) -> None:
    """Read KEY=VALUE lines from the project's .env file into os.environ.

    Variables already set in the environment win, so a real environment variable
    always overrides the file. Blank lines and lines starting with # are ignored.
    """
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


_load_env_file()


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
    # Free tiers limit requests per minute: calls to this model are spaced at least
    # this many seconds apart (0 = no pacing). Only back-to-back calls ever wait.
    min_interval_s: float = 0.0


def configured_models() -> dict[str, ModelConfig]:
    return {
        "Model A": ModelConfig(
            label="Model A",
            provider="openai_compatible",
            model=_setting("MODEL_A_NAME", "openai/gpt-oss-120b"),
            api_key=_setting("MODEL_A_API_KEY"),
            base_url=_setting("MODEL_A_BASE_URL", "https://api.groq.com/openai/v1"),
            min_interval_s=float(_setting("MODEL_A_MIN_INTERVAL_S", "0") or 0),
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
            # Gemini's free tier allows only a few requests per minute.
            min_interval_s=float(_setting("MODEL_B_MIN_INTERVAL_S", "12") or 0),
        ),
    }


def available_models() -> dict[str, ModelConfig]:
    return {k: v for k, v in configured_models().items() if v.api_key}


def _error_detail(e) -> str:
    """The provider's own error text (Gemini wraps it in a list), else the SDK message."""
    body = e.body[0] if isinstance(e.body, list) and e.body else e.body
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and inner.get("message"):
            return inner["message"]
    return e.message


_last_call: dict[str, float] = {}


def _pace(cfg: ModelConfig) -> None:
    """Wait, if needed, so calls to one model stay min_interval_s apart."""
    if cfg.min_interval_s <= 0:
        return
    key = f"{cfg.base_url}|{cfg.model}"
    wait = _last_call.get(key, float("-inf")) + cfg.min_interval_s - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call[key] = time.monotonic()


def _retry_wait(e, attempt: int) -> float:
    """Seconds to wait before retrying: what the provider asks for, else a growing pause.

    Groq sends a "retry-after" header and Gemini says "retry in 7.6s" in the message;
    free tiers count tokens per minute, so the wait can be close to a minute.
    """
    import re

    wait = 2 * 2 ** attempt
    asked = None
    try:
        asked = float(e.response.headers.get("retry-after"))
    except (AttributeError, TypeError, ValueError):
        m = re.search(r"(?:retry|try again) in ([0-9.]+)\s*(ms|s)", _error_detail(e), re.I)
        if m:
            asked = float(m.group(1)) / (1000 if m.group(2).lower() == "ms" else 1)
    if asked is not None:
        wait = max(wait, asked + 1)
    return min(wait, 90.0)


def _call_openai_compatible(cfg: ModelConfig, system: str, user: str,
                            max_tokens: int) -> LLMResult:
    import openai

    # A finite timeout so a stalled request fails instead of freezing the page;
    # the SDK's own retries are off because the loop below handles them.
    timeout = float(_setting("LLM_TIMEOUT_S", "180") or 180)
    client = openai.OpenAI(api_key=cfg.api_key, base_url=cfg.base_url,
                           timeout=timeout, max_retries=0)
    start = time.perf_counter()
    # Free tiers often answer 429 (rate limit) or 503 (model busy) for a moment,
    # so those are retried a few times with a growing pause before giving up.
    retry_codes = {429, 500, 502, 503, 504}
    attempts = 5
    for attempt in range(attempts):
        _pace(cfg)
        try:
            response = client.chat.completions.create(
                model=cfg.model,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
            )
            break
        except openai.APIStatusError as e:
            if e.status_code in retry_codes and attempt < attempts - 1:
                time.sleep(_retry_wait(e, attempt))
                continue
            return LLMResult("", cfg.model, cfg.provider, latency_s=time.perf_counter() - start,
                             error=f"API error {e.status_code}: {_error_detail(e)}")
        except openai.APIConnectionError as e:  # also covers timeouts
            if attempt < attempts - 1:
                time.sleep(2 * 2 ** attempt)
                continue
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
