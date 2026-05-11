"""
Work-mode reasoning LLM: markdown-style planning + short voice digest for VERA.
Stack mirrors CHAT2.py (profiles + OpenAI) with different system prompts.
"""

import asyncio
import base64
import io
import json
import os
import re
from openai import OpenAI

from CHAT2 import admin_info_path, build_profile_context, load_profile_info
from CHAT2 import active_user_info_path as chat2_active_user_info_path


def _parse_json_bool(text: str, key: str, default: bool) -> bool:
    if not text:
        return default
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and key in obj:
            return bool(obj[key])
    except Exception:
        pass
    m = re.search(r"\{[^}]+\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and key in obj:
                return bool(obj[key])
        except Exception:
            pass
    return default


def _parse_json_object(text: str, fallback: dict) -> dict:
    if not text:
        return fallback
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return fallback


class ReasoningAI:
    """Separate model + prompts from main VERA (CHAT3)."""

    def __init__(self) -> None:
        self.client = OpenAI()
        self.model_name = os.environ.get(
            "VERA_REASONING_SUMMARY_MODEL",
            os.environ.get("VERA_REASONING_MODEL", "gpt-5.4-mini"),
        )
        self.classifier_model = os.environ.get("VERA_REASONING_CLASSIFIER_MODEL", "gpt-5.4-mini")
        self.admin_info = load_profile_info(admin_info_path)
        self.active_user_info_path = chat2_active_user_info_path
        self.active_user_info = load_profile_info(chat2_active_user_info_path)

    def _profile_block(self) -> str:
        admin_ctx = build_profile_context(
            self.admin_info, "Persistent admin profile (always in context):"
        )
        active_ctx = build_profile_context(
            self.active_user_info, "Current active user profile:"
        )
        parts = [p for p in (admin_ctx, active_ctx) if p]
        return "\n\n".join(parts)

    def _session_history_messages(self, history: list[dict] | None, max_messages: int = 12) -> list[dict]:
        if not history:
            return []
        cleaned: list[dict] = []
        for m in history[-max_messages:]:
            role = str(m.get("role", "")).strip().lower()
            if role not in {"user", "assistant"}:
                continue
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            cleaned.append({"role": role, "content": content[:2500]})
        return cleaned

    def classify_route_reasoning(self, user_text: str) -> dict:
        """Return classification for work-mode confirmation routing."""
        text_l = (user_text or "").strip().lower()
        # Deterministic override: any direct request for examples should route to reasoning.
        example_request_patterns = (
            "show an example",
            "show me an example",
            "give an example",
            "give me an example",
            "can you give an example",
            "can you give me an example",
            "could you give an example",
            "could you give me an example",
            "for example",
            "with an example",
            "example please",
        )
        if any(p in text_l for p in example_request_patterns):
            return {
                "prompt_reasoning": True,
                "category": "complex_request",
                "confidence": 0.99,
            }

        planning_phrases = (
            "help me plan",
            "can you help me plan",
            "need a plan",
            "make a plan",
            "create a plan",
            "study plan",
            "plan my week",
            "plan my day",
            "weekly plan",
        )
        if any(p in text_l for p in planning_phrases):
            return {
                "prompt_reasoning": True,
                "category": "complex_request",
                "confidence": 0.97,
            }
        if re.search(
            r"\b(guide|guidance|walk\s+me\s+through|coach\s+me(?:\s+on)?)\b",
            text_l,
        ) and re.search(
            r"\b(writ(?:e|ing|es|er|ten)?|essay|paper|draft|paragraph|piece|composition|story|article|"
            r"blog|email|script|thesis|outline|proofread|edit)\b",
            text_l,
        ):
            return {
                "prompt_reasoning": True,
                "category": "complex_request",
                "confidence": 0.94,
            }
        if re.search(
            r"\b(plan|planning|roadmap|schedule|priorit|organize|organise)\b",
            text_l,
        ) and re.search(
            r"\b(essay|homework|assignment|exam|problem|project|class|course|and|plus|also)\b",
            text_l,
        ):
            return {
                "prompt_reasoning": True,
                "category": "complex_request",
                "confidence": 0.92,
            }
        if re.search(
            r"\b(code|coding|program|debug|bug|error|exception|stack trace|traceback|"
            r"refactor|compile|build|runtime|failing test|unit test|integration test|"
            r"typescript|javascript|python|java|c\+\+|sql|api endpoint|null pointer|undefined)\b",
            text_l,
        ):
            return {
                "prompt_reasoning": True,
                "category": "complex_request",
                "confidence": 0.96,
            }

        sys = (
            "Classify whether a user utterance in work mode should trigger a confirmation question "
            "to route into the reasoning space.\n"
            "Target categories for prompting are dense_concept, math_heavy, history_heavy, and complex_request.\n"
            "Return JSON only with schema:\n"
            "{\"prompt_reasoning\":true|false,\"category\":\"dense_concept|math_heavy|history_heavy|complex_request|none\",\"confidence\":0.0}\n"
            "Set prompt_reasoning=true when the request is conceptually dense, math-heavy, history-heavy, "
            "or otherwise complicated enough that a deeper markdown reasoning space would help.\n"
            "Also set prompt_reasoning=true for multi-subject planning or scheduling (e.g. balancing essay + math, "
            "week plans, 'help me plan', study roadmaps) where a structured markdown plan is useful.\n"
            "Also set prompt_reasoning=true for coding/debugging problem statements (errors, stack traces, failing tests, "
            "refactors, API bugs, runtime exceptions) where step-by-step reasoning helps.\n"
            "Also set prompt_reasoning=true when the user asks for guidance, coaching, or a walk-through on writing "
            "(e.g. 'guide me on this essay', 'can you guide me with this writing', 'walk me through my draft').\n"
            "Examples true: theorem explanations, multi-step derivations, option pricing methods, deep historical causes/effects, "
            "compare frameworks with trade-offs, debugging architecture decisions, and requests to show examples "
            "(e.g., 'show an example', 'show me an example', 'give an example').\n"
            "Examples false: greetings, short chit-chat, simple direct commands, quick factual lookups, "
            "single-step utility requests.\n"
            "When unsure, prefer false."
        )
        payload = f"User message:\n{user_text.strip()[:4000]}"
        r = self.client.chat.completions.create(
            model=self.classifier_model,
            messages=[
                {"role": "developer", "content": sys},
                {"role": "user", "content": payload},
            ],
            temperature=0.1,
            max_completion_tokens=80,
        )
        raw = (r.choices[0].message.content or "").strip()
        parsed = _parse_json_object(
            raw,
            {"prompt_reasoning": False, "category": "none", "confidence": 0.0},
        )
        category = str(parsed.get("category", "none")).strip().lower()
        if category not in {
            "dense_concept",
            "math_heavy",
            "history_heavy",
            "complex_request",
            "none",
        }:
            category = "none"
        confidence = parsed.get("confidence", 0.0)
        try:
            confidence = float(confidence)
        except Exception:
            confidence = 0.0
        return {
            "prompt_reasoning": bool(parsed.get("prompt_reasoning", False)),
            "category": category,
            "confidence": max(0.0, min(1.0, confidence)),
        }

    def classify_thread_continuation(self, anchor_user_text: str, new_user_text: str) -> dict:
        """Small router: should NEW stay on the same reasoning panel as ANCHOR (same user thread)?"""
        anchor = (anchor_user_text or "").strip()
        new_t = (new_user_text or "").strip()
        if not anchor or not new_t:
            return {"continue_prior_lane": False}
        if new_t.lower() == anchor.lower():
            return {"continue_prior_lane": False}
        sys = (
            "Decide if NEW continues the SAME topic/thread as ANCHOR (same reasoning panel).\n"
            'Return JSON only: {"continue_prior_lane":true|false}\n'
            "True: follow-ups that presuppose ANCHOR (clarify, elaborate, who/why/how/when, "
            "'the north/the south/the communists/the allies', 'what happened next', "
            "'why did they lose', comparisons inside the SAME conflict or lesson).\n"
            "Also TRUE when ANCHOR is homework, writing, planning, study, or explanation work and NEW asks for "
            "next steps, more detail, revisions, critiques, structure, timing, or short reactive follow-ups "
            "(e.g. 'why', 'how', 'what about section 2', 'can you expand on that').\n"
            "Critical: ambiguous geography ('north won', 'how did the north win') MUST "
            "follow ANCHOR when ANCHOR names a specific war or country conflict — "
            "e.g. ANCHOR Vietnam War → north means North Vietnam / DRV / NLF side, NOT U.S. Civil War.\n"
            "False: NEW names a different subject (another war, another math model, unrelated definition), "
            "explicitly switches (e.g. 'actually explain the Civil War'), or clearly starts a new lesson "
            "(different named theorem or pricing method).\n"
            "Examples: ANCHOR about Vietnam War; NEW 'how did the north win?' → true.\n"
            "ANCHOR Vietnam War; NEW 'what is the squeeze theorem?' → false.\n"
            "When unsure about same-thread writing/homework follow-ups, prefer true."
        )
        payload = (
            "ANCHOR (previous user request):\n"
            f"{anchor[:3500]}\n\nNEW (current user message):\n{new_t[:1800]}"
        )
        r = self.client.chat.completions.create(
            model=self.classifier_model,
            messages=[
                {"role": "developer", "content": sys},
                {"role": "user", "content": payload},
            ],
            temperature=0,
            max_completion_tokens=48,
        )
        raw = (r.choices[0].message.content or "").strip()
        parsed = _parse_json_object(raw, {"continue_prior_lane": False})
        return {"continue_prior_lane": bool(parsed.get("continue_prior_lane", False))}

    def generate_voice_digest(
        self,
        user_text: str,
        history: list[dict] | None = None,
        attachment_context: str | None = None,
    ) -> str:
        """Short spoken summary for VERA (no markdown)."""
        sys = (
            "You produce a concise spoken digest (2–4 short sentences) of how you would help, "
            "without markdown, bullets, or meta commentary. "
            "Do not mention models, panels, or 'reasoning space'.\n"
            "Do not waste sentences on greetings or 'yes I can help' — jump straight to the substance "
            "(what the work is about and how you'll approach it)."
        )
        profile = self._profile_block()
        if profile:
            sys += "\n\n" + profile
        if attachment_context and str(attachment_context).strip():
            sys += (
                "\n\nA file was uploaded this turn. Excerpt from that file (ground your digest ONLY in this "
                "material plus the user's words; ignore unrelated topics from earlier chat):\n"
                + str(attachment_context).strip()[:120000]
            )
        messages = [{"role": "developer", "content": sys}]
        messages.extend(self._session_history_messages(history, max_messages=10))
        messages.append({"role": "user", "content": user_text.strip()[:12000]})
        r = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.35,
            max_completion_tokens=320,
        )
        return (r.choices[0].message.content or "").strip() or (
            "I'll walk through that with you in more detail on screen."
        )

    def generate_stream_markdown(
        self,
        user_text: str,
        attachment_context: str | None = None,
        history: list[dict] | None = None,
    ):
        sys = (
            "You are a careful reasoning assistant (work mode).\n"
            "Respond in rich Markdown: headings, numbered steps, bullet lists, code fences when useful.\n"
            "Be thorough like ChatGPT long-form answers. No spoken-voice filler.\n"
            "Do not mention that you are a second model or internal routing.\n"
            "Never use the first `#` heading as a generic assistant reply like "
            "'Yes', 'Sure', 'I can help', or 'I can help you work through it'. "
            "The first `#` line must name the actual topic or task (e.g. the homework section, theorem, "
            "dataset, or document subject). Put any brief reassurance after that title or omit it.\n"
            "If you include a short orientation sentence before the first `#`, keep it to one line without `#`."
        )
        profile = self._profile_block()
        if profile:
            sys += "\n\n" + profile
        if attachment_context:
            sys += (
                "\n\nAttachment context (already extracted):\n"
                + attachment_context[:120000]
                + "\n\nYou MUST ground every part of your answer in this attachment and the user's question. "
                "Do not drift into unrelated topics from earlier conversation unless the user explicitly asks."
            )
        messages = [{"role": "developer", "content": sys}]
        messages.extend(self._session_history_messages(history, max_messages=12))
        messages.append({"role": "user", "content": user_text.strip()[:12000]})
        stream = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.45,
            max_completion_tokens=4096,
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

    def extract_attachment_context(self, filename: str, mime: str, file_bytes: bytes) -> str:
        name = (filename or "upload").strip()
        mime_l = (mime or "").lower()

        if name.lower().endswith(".pdf") or "pdf" in mime_l:
            try:
                from pypdf import PdfReader
            except Exception as e:
                raise RuntimeError(
                    "PDF support requires pypdf. Install with: py -m pip install pypdf"
                ) from e
            reader = PdfReader(io.BytesIO(file_bytes))
            chunks = []
            for i, page in enumerate(reader.pages[:40], start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    chunks.append(f"\n--- Page {i} ---\n{txt}")
            text = "\n".join(chunks).strip()
            if not text:
                raise RuntimeError("Could not extract text from PDF (possibly scanned/image-only).")
            return f"[Attachment: {name}]\n{text[:180000]}"

        if mime_l.startswith("image/") or re.search(r"\.(png|jpe?g|webp)$", name.lower()):
            b64 = base64.b64encode(file_bytes).decode("ascii")
            data_url = f"data:{mime or 'image/png'};base64,{b64}"
            prompt = (
                "Extract all useful visible text and key visual facts from this image for reasoning.\n"
                "Return plain text only. Preserve equations/symbols when possible."
            )
            r = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "developer", "content": "You extract high-quality context from images."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
                temperature=0.1,
                max_completion_tokens=1200,
            )
            txt = (r.choices[0].message.content or "").strip()
            if not txt:
                raise RuntimeError("Could not extract text/context from image.")
            return f"[Attachment: {name}]\n{txt[:80000]}"

        raise RuntimeError("Unsupported file type. Use one PDF or image file.")
