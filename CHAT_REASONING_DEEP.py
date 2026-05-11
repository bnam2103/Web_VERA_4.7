"""
Deep work-mode reasoning model for markdown generation.
Uses separate model settings from fast summary/classifier path.
"""

from __future__ import annotations

import asyncio
import os

from CHAT_REASONING import ReasoningAI


class ReasoningDeepAI(ReasoningAI):
    """Dedicated deep-reasoning markdown path (separate model config)."""

    def __init__(self) -> None:
        super().__init__()
        self.deep_model_name = os.environ.get("VERA_REASONING_DEEP_MODEL", "gpt-5.4")
        self.deep_reasoning_effort = os.environ.get("VERA_REASONING_DEEP_REASONING_EFFORT", "high").strip().lower()
        self.deep_max_tokens = int(os.environ.get("VERA_REASONING_DEEP_MAX_TOKENS", "6144"))
        self.deep_temperature = float(os.environ.get("VERA_REASONING_DEEP_TEMPERATURE", "0.35"))

    def generate_stream_markdown(
        self,
        user_text: str,
        attachment_context: str | None = None,
        history: list[dict] | None = None,
    ):
        sys = (
            "You are a careful deep reasoning assistant (work mode).\n"
            "Respond in rich Markdown: headings, numbered steps, bullet lists, and code fences when useful.\n"
            "Prioritize correctness and depth. Show assumptions and edge cases when relevant.\n"
            "Do not mention models or internal routing.\n"
            "Never use the first `#` heading as generic filler (e.g., 'Yes', 'Sure').\n"
            "The first `#` must be the actual task/topic name.\n"
        )
        profile = self._profile_block()
        if profile:
            sys += "\n\n" + profile
        if attachment_context:
            sys += (
                "\n\nAttachment context (already extracted):\n"
                + attachment_context[:120000]
                + "\n\nGround your answer in this attachment and the user's question."
            )
        messages = [{"role": "developer", "content": sys}]
        messages.extend(self._session_history_messages(history, max_messages=12))
        messages.append({"role": "user", "content": user_text.strip()[:12000]})

        # Some model/runtime combos reject reasoning_effort (or specific values like xhigh).
        # Fall back to a plain streaming request so markdown still renders instead of failing the lane.
        try:
            stream = self.client.chat.completions.create(
                model=self.deep_model_name,
                messages=messages,
                temperature=self.deep_temperature,
                max_completion_tokens=self.deep_max_tokens,
                stream=True,
                reasoning_effort=self.deep_reasoning_effort,
            )
        except Exception as e:
            print(
                "[ReasoningDeepAI] reasoning_effort rejected; retrying without it:",
                str(e)[:240],
            )
            stream = self.client.chat.completions.create(
                model=self.deep_model_name,
                messages=messages,
                temperature=self.deep_temperature,
                max_completion_tokens=self.deep_max_tokens,
                stream=True,
            )

        for chunk in stream:
            choice = chunk.choices[0] if chunk.choices else None
            if not choice:
                continue
            delta = choice.delta.content or ""
            if delta:
                yield delta

    async def async_generate_stream_markdown(
        self,
        user_text: str,
        attachment_context: str | None = None,
        history: list[dict] | None = None,
    ):
        _exhausted = object()
        it = iter(
            self.generate_stream_markdown(
                user_text,
                attachment_context=attachment_context,
                history=history,
            )
        )
        while True:
            delta = await asyncio.to_thread(next, it, _exhausted)
            if delta is _exhausted:
                break
            yield delta
