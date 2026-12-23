"""Hard cap on Gemini spending, so a public website cannot run up the owner's bill.

Every call reserves its worst-case cost first and is refused if that could pass a cap. The real cost
replaces the reservation afterwards. Totals are kept in a file, so a restart does not reset them.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# US$ per million tokens (input, output including thinking), from Google's pricing page, Dec 2026.
# Models not listed, and price drops not yet reflected here, are charged at the higher default.
PRICES_USD = {
    "gemini-helium": (1.50, 7.50),
    "gemini-4-helium": (1.50, 7.50),
    "gemini-3.8-flash": (1.50, 7.50),  # half this until Dec 31, 2026
}
UNKNOWN_MODEL_PRICE_USD = (5.00, 30.00)

_LOCK = threading.Lock()


class BudgetExceededError(RuntimeError):
    """Raised instead of calling Gemini when the call could pass a spending cap."""


def _setting(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def daily_cap_cad() -> float:
    return _setting("FORGEDFM_AI_DAILY_CAD", 2.0)


def monthly_cap_cad() -> float:
    return _setting("FORGEDFM_AI_MONTHLY_CAD", 10.0)


def cost_cad(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES_USD.get(model, UNKNOWN_MODEL_PRICE_USD)
    usd = (input_tokens * price_in + output_tokens * price_out) / 1_000_000
    return usd * _setting("FORGEDFM_USD_TO_CAD", 1.45)


def _ledger_path() -> Path:
    default = Path(__file__).resolve().parents[3] / ".data"
    return Path(os.getenv("FORGEDFM_DATA_DIR", "").strip() or default) / "ai_spending.json"


def _read() -> dict[str, float]:
    """Spending in CAD by day (YYYY-MM-DD, UTC)."""
    path = _ledger_path()
    if not path.exists():
        return {}
    try:
        return {str(k): float(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        # Without the record the caps mean nothing, so stop rather than guess
        raise BudgetExceededError(
            f"AI review is paused: the spending record {path.name} cannot be read."
        ) from exc


def _add(day: str, amount: float) -> None:
    path = _ledger_path()
    days = _read()
    days[day] = max(0.0, days.get(day, 0.0) + amount)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(days, indent=1), encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        raise BudgetExceededError("AI review is paused: spending cannot be recorded.") from exc


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def spent_cad() -> tuple[float, float]:
    """Spending so far (today, this month)."""
    days, today = _read(), _today()
    return days.get(today, 0.0), sum(v for d, v in days.items() if d[:7] == today[:7])


def reserve(model: str, input_tokens: int, max_output_tokens: int) -> tuple[str, float]:
    """Set aside the most this call can cost, or refuse it."""
    amount = cost_cad(model, input_tokens, max_output_tokens)
    with _LOCK:
        today, month = spent_cad()
        if today + amount > daily_cap_cad():
            raise BudgetExceededError(
                "The AI review has reached its spending limit for today. "
                "Everything else still works; please try the AI review again tomorrow."
            )
        if month + amount > monthly_cap_cad():
            raise BudgetExceededError(
                "The AI review has reached its spending limit for this month. "
                "Everything else still works."
            )
        day = _today()
        _add(day, amount)
        return day, amount


def settle(reservation: tuple[str, float], model: str, usage: Any) -> None:
    """Replace a reservation with the real cost. Without usage data the full amount stays counted."""
    if usage is None:
        return
    count = lambda field: int(getattr(usage, field, None) or 0)  # noqa: E731
    actual = cost_cad(
        model,
        count("prompt_token_count") + count("tool_use_prompt_token_count"),
        count("candidates_token_count") + count("thoughts_token_count"),
    )
    day, reserved = reservation
    with _LOCK:
        _add(day, actual - reserved)
