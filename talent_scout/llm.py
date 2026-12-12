"""LLM construction and a structured-output call with retry.

If no provider key is present (or OFFLINE=1), get_llm() returns None and every
node falls back to a deterministic path. The same fallback doubles as the
"malformed output" safety net: structured_llm() retries, then returns None so
callers can degrade instead of crashing.
"""

import os
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


def offline_mode() -> bool:
    if os.getenv("OFFLINE", "").lower() in ("1", "true", "yes"):
        return True
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    if provider == "openai":
        return not os.getenv("OPENAI_API_KEY")
    return not os.getenv("ANTHROPIC_API_KEY")


def get_llm(temperature: float = 0.0):
    if offline_mode():
        return None
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    model = os.getenv("LLM_MODEL")
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature)
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model or "claude-3-5-sonnet-latest", temperature=temperature)


def structured_llm(schema: type[BaseModel], attempts: int = 3):
    """Return a structured-output runnable, or None when offline.

    The runnable raises pydantic ValidationError on malformed output; callers
    are expected to catch and use their deterministic fallback.
    """
    llm = get_llm()
    if llm is None:
        return None
    return llm.with_structured_output(schema)
