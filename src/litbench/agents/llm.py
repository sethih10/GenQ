"""The LLM client every agent in `agents/` calls. Control plane only.

Structure borrowed deliberately from LeMat-Synth's `utils/llms.py`: a
name -> config registry, resolved at call time, so swapping the model behind
an agent costs a string rather than a code change. That matters because M4's
acceptance criterion is per-agent precision/recall, and comparing two
extractor models is the main thing you do with it
(NOTES/lemat-integration.md).

What is *not* borrowed is their transport. Their `ClaudeAPIClient` hardcodes
Anthropic and carries a price table that raises `ValueError` on an
unrecognised model name, so it would reject every Aitta model by
construction. This speaks plain OpenAI-compatible HTTP over the standard
library, which is all Aitta needs and adds no dependency.

**No API key ever reaches a job script** (PLAN.md S5.1). The key is read from
the environment on the control plane; `execute/offline.py` would fail a task
that tried to call out.

Operational behaviour here is not incidental -- every line of it was measured
against Aitta on 2026-08-21 and is written up in NOTES/llm-inference.md:

- **Models cold-start**, and the first request to a sleeping model can exceed
  the gateway's own timeout. A 504 from the proxy is a *retry*, not a failure.
- **Thinking mode silently returns an empty string** when reasoning exhausts
  `max_tokens`. No error, no warning. An empty extraction is indistinguishable
  from "the paper stated nothing", and a fabricated `missing` corrupts S7 M6's
  headline number -- so `enable_thinking` is off by default and an empty
  response raises.

## Throughput, and why it is an open problem

Measured on one real extraction: 2,659 prompt tokens in, **5,670 completion
tokens out, 582 s wall** -- for roughly 1,300 characters of JSON, which is
about 400 tokens of actual answer. Something is generating ~10x the output we
keep, and `reasoning_content` came back empty, so it is not reasoning we can
see.

At that rate M6's 400 papers costs **~66 hours** of wall time. That is not
fatal (it is control-plane time, not allocation) but it is far too slow to
iterate on prompts, which is the main thing M4 does.

Three things to try, cheapest first, none done yet:

1. **Split the call.** One prompt currently asks for method fields, system
   fields and observables together, so the output is long and the whole thing
   retries as a unit. Two short calls would likely be faster than one long one
   and would isolate failures per field group.
2. **Try other models.** `gpt-oss-120b` and `ministral-3-14b` are registered
   and untimed. Throughput per model has not been measured, only capability.
3. **Verify `enable_thinking` is honoured.** It is passed in
   `chat_template_kwargs`, which vLLM applies only if the model's chat
   template reads it. If Qwen3.6's template ignores the flag, the tokens are
   silent reasoning and a different model or an explicit `/no_think` prefix is
   the fix.

Do not optimise this before M4's accuracy is settled -- a fast wrong extractor
is worth nothing -- but do not let it be discovered at corpus scale either.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

AITTA_BASE_URL = "https://aitta-api.csc.fi/openai/v1"


def load_dotenv(path: "str | os.PathLike[str]" = ".env") -> list[str]:
    """Read an untracked `.env` into the environment. Control plane only.

    Hand-rolled rather than depending on `python-dotenv`, because the run half
    must stay dependency-light and this is fifteen lines. It handles the three
    shapes a real `.env` actually takes -- `KEY=value`, `export KEY=value`, and
    quoted values -- because the first version handled only the first, and a
    token that silently failed to load produced "AITTA_API_KEY is not set" on
    a machine where it plainly was.

    Existing environment variables win: an explicitly exported key should not
    be overridden by a file.

    Returns the names it set, never the values.
    """
    file = Path(path)
    if not file.is_file():
        return []
    loaded: list[str] = []
    for line in file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


class LLMError(RuntimeError):
    """A call that did not produce usable output. Never returned as an empty
    result -- see the module docstring on why that is dangerous here."""


@dataclass(frozen=True)
class LLMConfig:
    model: str
    base_url: str = AITTA_BASE_URL
    api_key_env: str = "AITTA_API_KEY"
    # vLLM's chat-template switches. `enable_thinking: False` is not a
    # preference -- see the module docstring.
    chat_template_kwargs: dict[str, Any] = field(
        default_factory=lambda: {"enable_thinking": False}
    )
    # Measured: this prompt on a 6k-char excerpt cost 5670 completion tokens
    # on Qwen3.6-27B. At 4000 the answer was truncated and the API returned an
    # empty string with no error -- see the module docstring. Headroom here is
    # not generosity, it is the difference between an extraction and a
    # fabricated set of `missing` fields.
    max_tokens: int = 12000
    temperature: float = 0.0
    vision: bool = False


# Measured on Aitta 2026-08-21. `vision` is set from a real round-trip, not
# from a model card: Qwen3.6-27B read V0, E_min and the point count off a
# synthetic E(V) curve exactly right.
REGISTRY: dict[str, LLMConfig] = {
    "qwen3.6-27b": LLMConfig(model="Qwen/Qwen3.6-27B", vision=True),
    "qwen3.6-35b-a3b": LLMConfig(model="Qwen/Qwen3.6-35B-A3B", vision=True),
    "qwen3-vl-30b": LLMConfig(model="Qwen/Qwen3-VL-30B-A3B-Thinking", vision=True),
    "gemma-4-31b": LLMConfig(model="google/gemma-4-31b-it", vision=True),
    "ministral-3-14b": LLMConfig(model="mistralai/Ministral-3-14B-Reasoning-2512", vision=True),
    "gpt-oss-120b": LLMConfig(model="openai/gpt-oss-120b"),
    "llama-3.3-70b": LLMConfig(model="meta-llama/Llama-3.3-70B-Instruct"),
    "poro-2-70b": LLMConfig(model="LumiOpen/Llama-Poro-2-70B-Instruct"),
}

DEFAULT_MODEL = "qwen3.6-27b"


def resolve(name: str) -> LLMConfig:
    try:
        return REGISTRY[name]
    except KeyError:
        raise LLMError(
            f"unknown model '{name}'; registered: {sorted(REGISTRY)}. Add it to "
            "agents/llm.py rather than passing a raw id, so that which models "
            "have been exercised stays written down."
        ) from None


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: dict[str, Any]
    wall_seconds: float
    attempts: int


def chat(
    prompt: str,
    model: str = DEFAULT_MODEL,
    system: Optional[str] = None,
    image_b64: Optional[str] = None,
    timeout: float = 600.0,
    max_attempts: int = 3,
) -> LLMResponse:
    """One chat completion. Retries a cold start; refuses an empty answer."""
    config = resolve(model)
    key = os.environ.get(config.api_key_env)
    if not key:
        raise LLMError(
            f"{config.api_key_env} is not set. Aitta tokens come from "
            "https://aitta-auth.csc.fi/myToken and belong in the untracked, "
            "gitignored .env -- control plane only (PLAN.md S5.1)."
        )
    if image_b64 and not config.vision:
        raise LLMError(f"model '{model}' has no measured vision capability")

    content: Any = prompt
    if image_b64:
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": content}
    ]
    body = json.dumps(
        {
            "model": config.model,
            "messages": messages,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "chat_template_kwargs": config.chat_template_kwargs,
        }
    ).encode()

    started = time.time()
    last: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        request = urllib.request.Request(
            f"{config.base_url}/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read())
            message = payload["choices"][0]["message"]
            text = (message.get("content") or "").strip()
            if not text:
                # Measured failure mode, and the most dangerous one available:
                # reasoning consumed the whole budget and the API returned ""
                # with no error. Reported as a *failure*, because letting it
                # through means the paper appears to state nothing.
                raise LLMError(
                    f"{config.model} returned empty content after "
                    f"{payload.get('usage', {}).get('completion_tokens', '?')} completion "
                    "tokens -- reasoning likely exhausted max_tokens. An empty extraction "
                    "is indistinguishable from a `missing` field (PLAN.md S8)."
                )
            return LLMResponse(
                text=text,
                model=config.model,
                usage=payload.get("usage", {}),
                wall_seconds=time.time() - started,
                attempts=attempt,
            )
        except urllib.error.HTTPError as exc:
            last = exc
            # 504 is the gateway giving up on a cold model, not the model
            # failing; 429 is the documented rate limit. Both are retryable.
            if exc.code not in (429, 500, 502, 503, 504) or attempt == max_attempts:
                raise LLMError(f"HTTP {exc.code} from {config.base_url}: {exc.read()[:300]}")
            time.sleep(min(60.0, 10.0 * attempt))
        except TimeoutError as exc:
            last = exc
            if attempt == max_attempts:
                raise LLMError(f"{config.model} timed out after {max_attempts} attempts")
            time.sleep(10.0 * attempt)
    raise LLMError(f"{config.model} failed after {max_attempts} attempts: {last}")


def extract_json(text: str) -> Any:
    """Pull the JSON object out of a model's answer.

    Models fence their JSON, prefix it with prose, or both, regardless of what
    the prompt asked. Failing to parse raises rather than returning `{}`,
    because `{}` reads downstream as "the paper stated nothing".
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("```")[1]
        if stripped.lstrip().lower().startswith("json"):
            stripped = stripped.lstrip()[4:]
    stripped = stripped.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(stripped[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMError(f"could not parse JSON from model output: {text[:400]!r}")
