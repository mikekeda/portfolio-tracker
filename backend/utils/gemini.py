"""The one way to ask Gemini: at half price while Google has room for it, else at the normal price."""

import logging
from functools import lru_cache
from time import perf_counter, sleep
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

from config import GEMINI_API_KEY, GEMINI_MODEL, logger

# The SDK and its HTTP libraries log every request.
for name in ("google_genai", "httpx", "httpx2"):
    logging.getLogger(name).setLevel(logging.WARNING)

# How many questions a job has open at once: a Flex answer can take minutes.
PARALLEL_CALLS = 8

# Flex is half price but may queue a request or refuse it: https://aistudio.google.com/docs/flex-inference
FLEX_TIMEOUT = 600  # seconds
FLEX_WAITS = (15, 60)  # seconds before asking again after a refusal
NORMAL_TIMEOUT = 300
NORMAL_RETRIES = {"attempts": 3, "initial_delay": 10}


@lru_cache(maxsize=1)
def _client() -> genai.Client:
    return genai.Client(api_key=GEMINI_API_KEY)


def ask_gemini(
    ticker: str, contents: Any, schema: type[BaseModel], *, flex: bool, max_output_tokens: int | None = None
) -> types.GenerateContentResponse:
    """Ask for JSON in the shape of `schema`; the caller still has to validate it.

    `ticker` only names the question in the log. A `flex` answer can take minutes: pass False when somebody is waiting.
    Raises when Google rejects the request or has no answer at the normal price either.
    """
    client = _client()
    config = {
        "max_output_tokens": max_output_tokens,
        "response_mime_type": "application/json",
        "response_json_schema": schema.model_json_schema(),
    }
    start = perf_counter()
    response = _ask_flex(client, ticker, contents, config) if flex else None
    if response is None:
        http_options = {"timeout": NORMAL_TIMEOUT * 1000, "retry_options": NORMAL_RETRIES}
        response = client.models.generate_content(
            model=GEMINI_MODEL, contents=contents, config=config | {"http_options": http_options}
        )
    usage = response.usage_metadata or types.GenerateContentResponseUsageMetadata()
    logger.info(
        "%s: Gemini answered in %.0fs at the %s price | tokens: %s in, %s thinking, %s out | ended by %s",
        ticker,
        perf_counter() - start,
        "half" if usage.service_tier == types.ServiceTier.FLEX else "normal",
        usage.prompt_token_count,
        usage.thoughts_token_count,
        usage.candidates_token_count,
        response.candidates[0].finish_reason if response.candidates else None,
    )
    return response


def _ask_flex(
    client: genai.Client, ticker: str, contents: Any, config: dict[str, Any]
) -> types.GenerateContentResponse | None:
    """The half-price answer, or None when there is none: refused, timed out or failed."""
    config = config | {"service_tier": "flex", "http_options": {"timeout": FLEX_TIMEOUT * 1000}}
    for wait in (*FLEX_WAITS, 0):
        try:
            return client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
        except Exception as e:  # whatever is wrong with Flex, the normal price may still work
            if getattr(e, "code", None) not in (429, 503):
                logger.warning("%s: no half-price answer from Gemini: %r", ticker, e)
                break
            logger.info("%s: Gemini has no room at half price (%s)", ticker, e.code)
        sleep(wait)
    return None
