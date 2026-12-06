"""One ``complete()`` call over Anthropic, OpenAI, Amazon Bedrock and an OpenAI-compatible proxy, plus a dry-run client.

A request is a ``system`` string, a list of ``parts`` (preamble and log, the stable start of the
prompt) and a ``question``. The stable text comes first so providers can cache it across calls.

The SDKs are imported lazily and are not cc4lab dependencies:

    uv run --with anthropic python scripts/run_judge.py ... --provider anthropic

Keys are read from the environment: ``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``, or AWS credentials
for Bedrock. ``--provider llmproxy`` talks to any OpenAI-compatible server (LiteLLM, vLLM, ...) and
reads ``LLMPROXY_BASE_URL`` (for example ``https://host/v1``) and ``LLMPROXY_API_KEY``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

PROVIDERS = ("dry", "anthropic", "bedrock", "openai", "llmproxy")
DEFAULT_MODEL = {
    # the model is always named with --model
    "anthropic": None,
    "bedrock": None,
    "openai": None,
    "llmproxy": None,
    "dry": "dry-run",
}

PRICES = {
    # US dollars per million tokens (input, output), list prices of 2026-11-03
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Reply:
    text: str
    input_tokens: int = 0  # all input tokens, including any served from cache
    output_tokens: int = 0
    cached_tokens: int = 0  # the part of input_tokens read from the provider's cache
    stop: str = ""  # why the model stopped ("end_turn", "max_tokens", "refusal", ...)


def estimate_tokens(text: str) -> int:
    """Rough token count (4 characters per token), for the dry run."""
    return (len(text) + 3) // 4


def thinking_label(effort: str | None, thinking: bool | None) -> str:
    """The thinking controls a client sends with every call, as saved with each prediction."""
    parts = ([f"effort {effort}"] if effort else []) + ([] if thinking is None else ["on" if thinking else "off"])
    return ", ".join(parts) or "model default"


class DryRunClient:
    """Calls no model. Returns an empty reply and an estimated token count.

    The methods treat the empty reply as unreadable, so a dry run goes through the whole pipeline
    and reports how many calls a real run would make. Its accuracy is chance.
    """

    provider, model, thinking_setting = "dry", "dry-run", "none (dry run)"
    assumed_output_tokens = 200

    def complete(self, system: str, parts: list[str], question: str, *, cache: bool = False) -> Reply:
        del cache
        n_in = estimate_tokens(system) + sum(estimate_tokens(p) for p in parts) + estimate_tokens(question)
        return Reply("", n_in, self.assumed_output_tokens, 0, "dry_run")


class AnthropicClient:
    """Claude through the Anthropic API, or through Amazon Bedrock with ``bedrock_region`` set.

    ``effort`` is the thinking effort ("low" ... "max"); None leaves the model's default. No sampling
    parameters are sent. A refusal is returned as an empty reply with ``stop="refusal"``.
    """

    def __init__(self, model: str, *, effort: str | None = None, max_tokens: int = 16000, bedrock_region: str | None = None):
        import anthropic

        self._anthropic = anthropic
        if bedrock_region:
            self.provider = "bedrock"
            self._client = anthropic.AnthropicBedrockMantle(aws_region=bedrock_region)
        else:
            self.provider = "anthropic"
            self._client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    @property
    def thinking_setting(self) -> str:
        return thinking_label(self.effort, None)

    def complete(self, system: str, parts: list[str], question: str, *, cache: bool = False) -> Reply:
        content = [{"type": "text", "text": p} for p in parts]
        if cache and content:
            content[-1]["cache_control"] = {"type": "ephemeral"}
        content.append({"type": "text", "text": question})
        kwargs = {}
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            **kwargs,
        )
        usage = response.usage
        read = getattr(usage, "cache_read_input_tokens", 0) or 0
        written = getattr(usage, "cache_creation_input_tokens", 0) or 0
        text = "" if response.stop_reason == "refusal" else "".join(b.text for b in response.content if b.type == "text")
        return Reply(text, usage.input_tokens + read + written, usage.output_tokens, read, response.stop_reason or "")


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class OpenAIClient:
    """A chat model behind the OpenAI chat-completions protocol: OpenAI itself, or a compatible server.

    With ``base_url``/``api_key`` unset the SDK uses OpenAI and ``OPENAI_API_KEY``. A leading
    ``<think>...</think>`` block is removed from the reply. If the server rejects
    ``max_completion_tokens`` the call is retried once with ``max_tokens``; the thinking controls are
    kept on the retry, and a second rejection is raised.

    ``thinking=False`` sends ``chat_template_kwargs: {"enable_thinking": false}`` (vLLM, llama.cpp),
    ``True`` sends it as true, ``None`` sends nothing.
    """

    def __init__(self, model: str, *, effort: str | None = None, max_tokens: int = 16000,
                 base_url: str | None = None, api_key: str | None = None, provider: str = "openai",
                 thinking: bool | None = None):
        import openai

        self._openai = openai
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=8, timeout=1800)
        self.provider, self.model, self.effort, self.max_tokens = provider, model, effort, max_tokens
        self.thinking = thinking
        self._legacy = False

    def _create(self, messages, legacy: bool):
        kwargs = {}
        if self.thinking is not None:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": bool(self.thinking)}}
        if self.effort:
            kwargs["reasoning_effort"] = self.effort
        if legacy:
            return self._client.chat.completions.create(
                model=self.model, max_tokens=self.max_tokens, messages=messages, **kwargs)
        return self._client.chat.completions.create(
            model=self.model, max_completion_tokens=self.max_tokens, messages=messages, **kwargs)

    @property
    def thinking_setting(self) -> str:
        return thinking_label(self.effort, self.thinking)

    def complete(self, system: str, parts: list[str], question: str, *, cache: bool = False) -> Reply:
        del cache
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join([*parts, question])},
        ]
        legacy = self._legacy  # read once: other workers share the flag
        try:
            response = self._create(messages, legacy)
        except self._openai.BadRequestError:
            if legacy:
                raise
            try:
                response = self._create(messages, True)
                self._legacy = True
            except self._openai.BadRequestError as err:
                if self.effort or self.thinking is not None:
                    raise RuntimeError(
                        f"{self.provider}:{self.model} rejected the request with thinking setting "
                        f"{self.thinking_setting!r}. It is not retried without it, because the run would then "
                        "carry a setting the model never received. Use a setting this server accepts."
                    ) from err
                raise
        choice, usage = response.choices[0], response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        text = _THINK.sub("", choice.message.content or "").strip()
        return Reply(text, usage.prompt_tokens, usage.completion_tokens, cached, choice.finish_reason or "")


def make_client(provider: str, model: str | None = None, *, effort: str | None = None, region: str | None = None,
                thinking: bool | None = None, max_tokens: int = 16000):
    """Build the client for ``provider`` (one of ``PROVIDERS``)."""
    if provider == "dry":
        return DryRunClient()
    model = model or DEFAULT_MODEL.get(provider)
    if model is None:
        raise ValueError(f"provider {provider!r} has no default model; pass one")
    if provider in ("anthropic", "bedrock") and thinking is not None:
        raise ValueError(f"--thinking/--no-thinking is not forwarded by provider {provider!r}; use --effort there")
    if provider == "anthropic":
        return AnthropicClient(model, effort=effort, max_tokens=max_tokens)
    if provider == "bedrock":
        if not region:
            raise ValueError("bedrock needs an AWS region")
        return AnthropicClient(model, effort=effort, max_tokens=max_tokens, bedrock_region=region)
    if provider == "openai":
        return OpenAIClient(model, effort=effort, max_tokens=max_tokens, thinking=thinking)
    if provider == "llmproxy":
        base_url, api_key = os.environ.get("LLMPROXY_BASE_URL"), os.environ.get("LLMPROXY_API_KEY")
        if not base_url or not api_key:
            raise ValueError("llmproxy needs the environment variables LLMPROXY_BASE_URL and LLMPROXY_API_KEY")
        return OpenAIClient(model, effort=effort, max_tokens=max_tokens, base_url=base_url, api_key=api_key, provider="llmproxy", thinking=thinking)
    raise ValueError(f"unknown provider {provider!r}; choose from {PROVIDERS}")


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """List-price cost without cache discounts, or None if the model is not in ``PRICES``."""
    price = PRICES.get(model.removeprefix("anthropic."))
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6
