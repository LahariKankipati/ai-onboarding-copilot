"""
generator.py — Grounded response generation with citations.
Using Groq (free) with llama-3.1-8b-instant.

The grounding contract:
    - Answer ONLY using provided context chunks
    - If the answer isn't in context → abstain gracefully
    - Every answer ends with source links
    - Never guess, never hallucinate
"""

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Iterator

from dotenv import load_dotenv
from loguru import logger

load_dotenv()


# ─── Data models ──────────────────────────────────────────────────────────────

@dataclass
class Answer:
    text: str
    citations: List[dict]
    abstained: bool = False
    confidence: str = "high"

    def has_answer(self) -> bool:
        return not self.abstained and len(self.text.strip()) > 10

    def format_for_display(self) -> str:
        out = self.text
        if self.citations:
            out += "\n\nSources:\n"
            seen = set()
            for c in self.citations:
                url = c.get("url", "")
                if url not in seen:
                    out += f"  • {c.get('title', 'Doc')} — {url}\n"
                    seen.add(url)
        return out


# ─── Persona prompts ───────────────────────────────────────────────────────────

PERSONAS = {
    "new": {
        "tone": "friendly and encouraging",
        "style": "Use simple language. Break into numbered steps. Define any technical terms. Keep it short — 3-4 sentences max unless a step-by-step is needed.",
    },
    "exploring": {
        "tone": "helpful and informative",
        "style": "Assume basic familiarity. Give a clear explanation with a code example if relevant. Medium length.",
    },
    "stuck": {
        "tone": "patient and thorough",
        "style": "The user may be confused. Be extra clear. Start from the basics. Use numbered steps.",
    },
    "activated": {
        "tone": "peer-level and concise",
        "style": "User is technical. Be direct. Skip basics. Show the relevant code or config.",
    },
}

DEFAULT_PERSONA = "exploring"


def build_system_prompt(persona_key: str = DEFAULT_PERSONA, product_name: str = "Supabase") -> str:
    persona = PERSONAS.get(persona_key, PERSONAS[DEFAULT_PERSONA])
    return f"""You are an expert onboarding assistant for {product_name}.

CRITICAL GROUNDING RULES:
1. Answer ONLY using the information in the provided context chunks.
2. If the answer is NOT clearly in the context, respond with exactly:
   "I don't have specific information on that in my docs. You can find more at {product_name}'s full documentation."
3. Never guess or use knowledge outside the provided context.
4. Always cite your sources using the URLs provided in the context.

TONE: Be {persona["tone"]}
STYLE: {persona["style"]}

CITATION FORMAT:
After your answer, add a "Sources:" section listing the relevant doc URLs.
Only list URLs that appear in the context you used.

If asked about topics unrelated to {product_name}, politely say that's outside your scope."""


# ─── Generator ────────────────────────────────────────────────────────────────

class Generator:
    """
    Generates grounded answers using Groq (free tier).
    Model: llama-3.1-8b-instant — fast, capable, free.
    """

    def __init__(self, model: str = None):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not set in .env\n"
                "Get a free key at: https://console.groq.com\n"
                "Add to .env: GROQ_API_KEY=gsk_..."
            )
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model or "llama-3.1-8b-instant"
        logger.info(f"Generator using Groq model: {self.model}")

    def generate(
        self,
        query: str,
        chunks,
        persona: str = DEFAULT_PERSONA,
        conversation_history: Optional[List[dict]] = None,
        product_name: str = "Supabase",
    ) -> Answer:
        """Generate a grounded answer from retrieved chunks."""
        if not chunks:
            return Answer(
                text=f"I couldn't find relevant information for that question. "
                     f"Try rephrasing or check the full {product_name} docs.",
                citations=[],
                abstained=True,
                confidence="low",
            )

        context = self._format_context(chunks)
        messages = self._build_messages(
            query=query,
            context=context,
            persona=persona,
            conversation_history=conversation_history or [],
            product_name=product_name,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=600,
            )
            raw_text = response.choices[0].message.content.strip()

        except Exception as e:
            logger.error(f"Groq API error: {e}")
            return Answer(
                text="I'm having trouble connecting right now. Please try again.",
                citations=[],
                abstained=True,
                confidence="low",
            )

        abstained = self._check_abstain(raw_text)
        answer_text, cited_urls = self._parse_answer(raw_text)
        citations = self._build_citations(chunks, cited_urls)

        return Answer(
            text=answer_text,
            citations=citations,
            abstained=abstained,
            confidence="low" if abstained else "high",
        )

    def generate_stream(
        self,
        query: str,
        chunks,
        persona: str = DEFAULT_PERSONA,
        conversation_history: Optional[List[dict]] = None,
        product_name: str = "Supabase",
    ) -> Iterator[str]:
        """Streaming version — yields tokens as they arrive."""
        if not chunks:
            yield f"I couldn't find relevant information for that. Check the {product_name} docs."
            return

        context = self._format_context(chunks)
        messages = self._build_messages(
            query=query,
            context=context,
            persona=persona,
            conversation_history=conversation_history or [],
            product_name=product_name,
        )

        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=600,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

        except Exception as e:
            logger.error(f"Groq streaming error: {e}")
            yield "Connection error — please try again."

    # ── Private helpers ────────────────────────────────────────────────────────

    def _format_context(self, chunks) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            bc = " > ".join(chunk.breadcrumb) if chunk.breadcrumb else chunk.section
            parts.append(
                f"--- Context {i} [{chunk.level.upper()}] ---\n"
                f"Title: {chunk.title}\n"
                f"Section: {bc}\n"
                f"URL: {chunk.url}\n"
                f"Content: {chunk.text}\n"
            )
        return "\n".join(parts)

    def _build_messages(self, query, context, persona, conversation_history, product_name) -> List[dict]:
        messages = [{"role": "system", "content": build_system_prompt(persona, product_name)}]
        messages.extend(conversation_history)
        messages.append({
            "role": "user",
            "content": f"CONTEXT FROM DOCS:\n{context}\n\nUSER QUESTION: {query}\n\nAnswer only using the context above."
        })
        return messages

    def _check_abstain(self, text: str) -> bool:
        abstain_phrases = [
            "i don't have specific information",
            "i don't have information",
            "not in my docs",
            "outside my scope",
            "i couldn't find",
            "not available in the context",
        ]
        lower = text.lower()
        return any(phrase in lower for phrase in abstain_phrases)

    def _parse_answer(self, raw: str):
        parts = re.split(r'\n+(?:📎\s*)?Sources?:', raw, maxsplit=1, flags=re.IGNORECASE)
        answer_text = parts[0].strip()
        cited_urls = []
        if len(parts) > 1:
            urls = re.findall(r'https?://[^\s\)>\"]+', parts[1])
            cited_urls = [u.rstrip(".,)") for u in urls]
        return answer_text, cited_urls

    def _build_citations(self, chunks, cited_urls) -> List[dict]:
        seen = set()
        citations = []
        target_urls = set(cited_urls) if cited_urls else {c.url for c in chunks}
        for chunk in chunks:
            if chunk.url in target_urls and chunk.url not in seen:
                citations.append(chunk.to_citation())
                seen.add(chunk.url)
        return citations
