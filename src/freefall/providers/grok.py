"""Grok's Responses API for the desktop planner."""

from ..config import GROK_BASE_URL
from .openai_responses import OpenAIResponses


def create(model, config):
    return OpenAIResponses(
        model,
        api_key=config.api_key("xai"),
        base_url=config.base_url("xai") or GROK_BASE_URL,
        vendor="xai",
    )
