"""OpenAI-compatible LLM client with streaming and tool-call support."""
from __future__ import annotations

import json
import time
from typing import Generator, Iterator, List, Optional

from .messages import LLMMessage, LLMResponse, LLMToolCall


class LLMClient:
    """Thin wrapper around the OpenAI SDK for any compatible endpoint."""

    def __init__(self, api_key: str, api_base: str, model: str, timeout: int = 120):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai package required: pip install openai") from e
        self._client = OpenAI(api_key=api_key, base_url=api_base, timeout=timeout)
        self.model = model

    # ------------------------------------------------------------------ #
    # Core call                                                            #
    # ------------------------------------------------------------------ #
    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[dict]] = None,
        tool_choice: str = "auto",
        max_retries: int = 3,
    ) -> LLMResponse:
        oai_messages = [self._to_oai(m) for m in messages]
        kwargs: dict = dict(model=self.model, messages=oai_messages)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                return self._parse_response(resp)
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM call failed after {max_retries} retries: {last_exc}") from last_exc

    def stream_chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[dict]] = None,
        tool_choice: str = "auto",
    ) -> Generator[dict, None, LLMResponse]:
        """
        Yield dicts:
          {"type": "thinking", "text": "..."}   — reasoning tokens
          {"type": "text",     "text": "..."}   — content tokens
          {"type": "tool_call","name": "...", "id": "...", "arguments": "..."}
        Returns the assembled LLMResponse via StopIteration.value.
        """
        oai_messages = [self._to_oai(m) for m in messages]
        kwargs: dict = dict(model=self.model, messages=oai_messages, stream=True)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        full_content = ""
        full_thinking = ""
        tool_calls_raw: dict[int, dict] = {}   # index → partial tool call
        finish_reason = "stop"

        # Use create(stream=True) — works with all openai-compatible endpoints
        stream = self._client.chat.completions.create(**kwargs)
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

            # content tokens
            if delta.content:
                full_content += delta.content
                yield {"type": "text", "text": delta.content}

            # thinking tokens (DeepSeek-R1 / some providers use reasoning_content)
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                full_thinking += reasoning
                yield {"type": "thinking", "text": reasoning}

            # tool call deltas
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_raw:
                        tool_calls_raw[idx] = {"id": "", "name": "", "arguments": ""}
                    if tc.id:
                        tool_calls_raw[idx]["id"] += tc.id
                    if tc.function:
                        if tc.function.name:
                            tool_calls_raw[idx]["name"] += tc.function.name
                        if tc.function.arguments:
                            tool_calls_raw[idx]["arguments"] += tc.function.arguments

        # emit assembled tool calls
        parsed_tcs = []
        for idx in sorted(tool_calls_raw):
            raw = tool_calls_raw[idx]
            try:
                args = json.loads(raw["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            tc = LLMToolCall(id=raw["id"], name=raw["name"], arguments=args)
            parsed_tcs.append(tc)
            yield {"type": "tool_call", "name": raw["name"], "id": raw["id"], "arguments": args}

        return LLMResponse(
            content=full_content,
            tool_calls=parsed_tcs,
            thinking=full_thinking,
            finish_reason=finish_reason,
        )

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_oai(msg: LLMMessage) -> dict:
        d: dict = {"role": msg.role}
        if msg.content:
            d["content"] = msg.content
        if msg.tool_call_id:
            d["tool_call_id"] = msg.tool_call_id
        if msg.tool_calls:
            d["tool_calls"] = msg.tool_calls
        # DeepSeek thinking mode: reasoning_content must be echoed back in assistant messages
        if msg.reasoning_content:
            d["reasoning_content"] = msg.reasoning_content
        return d

    @staticmethod
    def _parse_response(resp) -> LLMResponse:
        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""
        thinking = getattr(msg, "reasoning_content", "") or ""
        tool_calls = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(LLMToolCall(id=tc.id, name=tc.function.name, arguments=args))
        usage = {}
        if resp.usage:
            usage = {"prompt": resp.usage.prompt_tokens, "completion": resp.usage.completion_tokens}
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            thinking=thinking,
            finish_reason=choice.finish_reason or "stop",
            usage=usage,
        )
