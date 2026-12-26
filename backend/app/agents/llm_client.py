from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Optional

from dotenv import load_dotenv

from backend.app.agents import budget

load_dotenv()

# Bounds the cost of one call: thinking counts as output, so this leaves room for both
MAX_OUTPUT_TOKENS = 12_000
GEMINI_TIMEOUT_MS = 90_000
# Enough for one agent's answer; stops a small local model that keeps repeating itself
LOCAL_MAX_OUTPUT_TOKENS = 4_096
LOCAL_TIMEOUT_S = 120.0


class LLMClientError(RuntimeError):
    """Raised when an LLM backend cannot be initialized, reached, or parsed."""


def get_model_name(mode: str) -> str:
    """Return the configured model name for the requested inference mode."""
    if mode == "local":
        return os.getenv("LOCAL_LLM_MODEL", "forge-dfm-local")
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, stripping optional markdown code fences."""
    text = (raw_text or "").strip()
    if not text:
        raise LLMClientError("Model returned an empty response.")

    # Strip ```json ... ``` or ``` ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise LLMClientError(f"Model did not return valid JSON: {text[:240]}")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"Failed to parse JSON from model output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMClientError("Expected a JSON object from model output.")
    return parsed


def _get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise LLMClientError(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=your_key to your .env file "
            "or switch to Air-Gapped Local mode."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise LLMClientError(
            "google-genai package is not installed. Run: pip install google-genai"
        ) from exc
    return genai.Client(api_key=api_key, http_options={"timeout": GEMINI_TIMEOUT_MS})


def _call_gemini(client: Any, model_name: str, contents: Any, config: Any, prompt_chars: int) -> Any:
    """Make one Gemini call within the spending caps."""
    try:
        # Three characters a token overestimates the input, which keeps the reservation safe
        reservation = budget.reserve(model_name, prompt_chars // 3 + 500, MAX_OUTPUT_TOKENS)
    except budget.BudgetExceededError as exc:
        raise LLMClientError(str(exc)) from exc
    try:
        resp = client.models.generate_content(model=model_name, contents=contents, config=config)
    except Exception as exc:
        # The reservation stays counted: a call that timed out may still be billed
        raise LLMClientError(f"Gemini API error ({model_name}): {exc}") from exc
    budget.settle(reservation, model_name, getattr(resp, "usage_metadata", None))
    return resp


def _local_base_url() -> str:
    return os.getenv("LOCAL_LLM_BASE_URL", "").strip() or "http://127.0.0.1:11434/v1"


def local_model_available() -> bool:
    """Whether a local model server answers. A hosted website normally has none."""
    try:
        from openai import OpenAI, OpenAIError
    except ImportError:
        return False
    client = OpenAI(
        base_url=_local_base_url(), api_key="local-airgapped", timeout=2.0, max_retries=0
    )
    try:
        client.models.list()
    except (OpenAIError, OSError, ValueError):
        return False
    return True


def local_prompt(system_prompt: str, user_prompt: str) -> str:
    return f"{system_prompt}\n\n{user_prompt}"


def _generate_local_json(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    base_url = _local_base_url()
    model_name = get_model_name("local")
    try:
        from openai import APIConnectionError, APITimeoutError, OpenAI
    except ImportError as exc:
        raise LLMClientError(
            "openai package is not installed for local mode. Run: pip install openai"
        ) from exc

    client = OpenAI(base_url=base_url, api_key="local-airgapped", timeout=LOCAL_TIMEOUT_S, max_retries=0)
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                # One message, because the model is trained on prompts laid out this way
                {"role": "user", "content": local_prompt(system_prompt, user_prompt)},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=LOCAL_MAX_OUTPUT_TOKENS,
            # Thinking takes minutes per agent on a home graphics card, so it is off by default
            reasoning_effort=os.getenv("LOCAL_LLM_REASONING", "").strip() or "none",
        )
    except (APIConnectionError, APITimeoutError, ConnectionError, OSError) as exc:
        raise LLMClientError(
            f"Could not reach Air-Gapped Local LLM server at {base_url} (model '{model_name}'). "
            "Start Ollama (`ollama serve` and `ollama run "
            f"{model_name}`) or your llama.cpp OpenAI-compatible server with the Adaption "
            "fine-tuned model, or set LOCAL_LLM_BASE_URL / LOCAL_LLM_MODEL in .env."
        ) from exc
    except Exception as exc:
        raise LLMClientError(
            f"Local LLM error at {base_url} using model '{model_name}': {exc}"
        ) from exc

    content = ""
    if resp.choices and resp.choices[0].message:
        content = resp.choices[0].message.content or ""
    return _extract_json_dict(content)


def generate_json(
    mode: str,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    """Generate a structured JSON object using either Gemini Cloud or Local OpenAI-compatible mode."""
    if mode == "local":
        return _generate_local_json(system_prompt, user_prompt)

    from google.genai import types

    client = _get_gemini_client()
    model_name = get_model_name("cloud")
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        temperature=0.2,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )
    resp = _call_gemini(
        client, model_name, user_prompt, config, len(system_prompt) + len(user_prompt)
    )

    return _extract_json_dict(getattr(resp, "text", "") or "")


def generate_json_with_tools(
    mode: str,
    system_prompt: str,
    user_prompt: str,
    function_declarations: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
    max_tool_calls: int = 3,
) -> dict[str, Any]:
    """Run an agent with Gemini function calling in cloud mode (capped at max_tool_calls).

    In local mode, falls back cleanly to single-pass JSON generation without external calls.
    """
    if mode == "local":
        return _generate_local_json(system_prompt, user_prompt)

    from google.genai import types

    client = _get_gemini_client()
    model_name = get_model_name("cloud")

    declarations = [
        types.FunctionDeclaration(**decl) for decl in function_declarations
    ]
    tool_config = [types.Tool(function_declarations=declarations)]
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=tool_config,
        temperature=0.2,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    contents: list[Any] = [user_prompt]
    calls_used = 0
    last_text = ""

    for _ in range(max_tool_calls + 2):
        prompt_chars = len(system_prompt) + len(str(declarations)) + sum(len(str(c)) for c in contents)
        resp = _call_gemini(client, model_name, contents, config, prompt_chars)

        function_calls = getattr(resp, "function_calls", None) or []
        if not function_calls:
            last_text = getattr(resp, "text", "") or ""
            break

        # Record the assistant turn with function call parts
        if getattr(resp, "candidates", None):
            contents.append(resp.candidates[0].content)

        response_parts: list[Any] = []
        for fc in function_calls:
            name = getattr(fc, "name", "")
            raw_args = getattr(fc, "args", {}) or {}
            args = dict(raw_args) if isinstance(raw_args, dict) else {}

            if calls_used >= max_tool_calls:
                result = {
                    "error": f"Tool call limit reached ({max_tool_calls} max). Finalize your JSON answer now."
                }
            else:
                calls_used += 1
                result = tool_executor(name, args)

            response_parts.append(
                types.Part.from_function_response(name=name, response=result)
            )

        contents.append(types.Content(role="user", parts=response_parts))

    try:
        return _extract_json_dict(last_text)
    except LLMClientError:
        # One concise formatting pass if the final tool-loop turn mixed prose with JSON
        return generate_json(
            mode="cloud",
            system_prompt="Convert the provided strategist notes into a single strict JSON object with keys: recommended_process, setup_plan, orientation_advice, what_if_findings. Do not invent numbers.",
            user_prompt=last_text or user_prompt,
        )
