"""Grounded answer generation with verifiable citations.

The LLM sees numbered sources [1]..[k] and must cite them inline. We then check
every citation in code: a marker that points to no source is removed and reported.
If nothing in the sources answers the question, the model must return the exact
refusal sentence, so "I don't know" is detectable rather than buried in prose.
"""

from __future__ import annotations

import re
import time
from collections import deque
from typing import Protocol

from pydantic import BaseModel

from rag.retrieve.hybrid import Retrieved

REFUSAL = "I could not find this in the Bangladesh Labour Act, 2006 (as amended up to 2018)."

SYSTEM_PROMPT = f"""You answer questions about the Bangladesh Labour Act, 2006 \
(as amended up to 2018) using ONLY the numbered sources provided.

Rules:
1. Every factual sentence must end with a citation in square brackets like [1] or [2][3],
   pointing to the source(s) that support it. Never cite a number that is not in the
   sources. Do not use any other citation format.
2. Use only information stated in the sources. Do not use outside knowledge, and do not
   guess numbers, days, amounts or penalties.
3. Quote exact figures (days, percentages, Taka amounts) as written in the source.
4. When a source sets different amounts or rules for different situations, give each one
   separately and say when it applies. Never present the rule for one situation as the
   general rule. Keep "whichever is higher" attached to the same amounts as in the source.
5. Always state the limits of the rule, even if the question does not ask: the minimum length
   of service or number of workers, documents or notice required, and any group of workers
   the source excludes.
6. If the sources do not contain the answer, reply with exactly this sentence and nothing
   else: "{REFUSAL}"
7. Be concise: at most 6 sentences, or a short list when there are several situations. No
   closing summary. Write plain text without bold or headings, in plain English for a worker
   or HR officer.
8. This is information about the law, not legal advice."""

# Placed after the question: the model skipped exclusions when only the rules above asked for them.
FINAL_CHECK = """Before answering, reread the source you rely on.
- If the amount depends on the situation, write one sentence per situation, each starting with
  the situation it applies to. Different situations are not alternatives to choose from.
- Words that close a list of situations, such as "for every completed year of service" or "or
  gratuity, whichever is higher", apply to each situation: repeat them in each sentence.
- If the rule does not apply to some workers ("Provided that", "shall not apply", "shall not be
  applicable"), name them.
- If it requires a minimum length of service or a document, say so.
Do not mention this check."""

_CITE = re.compile(r"\[(\d{1,2})\]")
# gpt-oss models sometimes emit their native browsing-style markers, e.g. "【1†L1-L3】".
_NATIVE_CITE = re.compile(r"【(\d{1,2})(?:†[^】]*)?】")


def normalize_markers(text: str) -> str:
    """Rewrite model-specific citation markers to the canonical [n] form."""
    return _NATIVE_CITE.sub(lambda m: f"[{m.group(1)}]", text)


class Citation(BaseModel):
    marker: int
    citation: str  # "§27(1)-(3A)"
    section_title: str
    chapter: str | None
    pages: str


class Answer(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[Citation]
    invalid_markers: list[int]  # markers the model invented (should be empty)
    contexts: list[str]  # chunk bodies given to the model (used by evaluation)


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


def format_sources(hits: list[Retrieved]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        blocks.append(f"[{i}] {c.citation} — {c.section_title}\n{c.body}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, hits: list[Retrieved]) -> str:
    return f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}\n\n{FINAL_CHECK}"


def postprocess(question: str, raw: str, hits: list[Retrieved]) -> Answer:
    text = normalize_markers(raw.strip()).replace("**", "")  # the page shows plain text
    refused = REFUSAL.lower().rstrip(".") in text.lower()
    used = [int(m) for m in _CITE.findall(text)]
    valid = sorted({m for m in used if 1 <= m <= len(hits)})
    invalid = sorted({m for m in used if not 1 <= m <= len(hits)})
    for m in invalid:  # strip hallucinated markers so the reader never sees a dead link
        text = text.replace(f"[{m}]", "")
    cites = []
    for m in valid:
        c = hits[m - 1].chunk
        pages = str(c.page_start) if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"
        cites.append(
            Citation(
                marker=m,
                citation=c.citation,
                section_title=c.section_title,
                chapter=c.chapter,
                pages=pages,
            )
        )
    return Answer(
        question=question,
        answer=REFUSAL if refused else text,
        refused=refused,
        citations=[] if refused else cites,
        invalid_markers=invalid,
        contexts=[h.chunk.body for h in hits],
    )


def generate_answer(question: str, hits: list[Retrieved], llm: LLM) -> Answer:
    if not hits:
        return postprocess(question, REFUSAL, hits)
    raw = llm.complete(SYSTEM_PROMPT, build_user_prompt(question, hits))
    return postprocess(question, raw, hits)


class TokenRateLimiter:
    """Sliding-window limiter: keep tokens used in any 60 s window under `tpm`.

    Free-tier Groq allows 8K tokens/min per model. Waiting before a call is cheaper
    than hitting 429s and backing off, and keeps a long evaluation run predictable.
    """

    def __init__(self, tpm: int, clock=time.monotonic, sleep=time.sleep):
        self.tpm, self.clock, self.sleep = tpm, clock, sleep
        self.events: deque[tuple[float, int]] = deque()

    def _used(self, now: float) -> int:
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()
        return sum(t for _, t in self.events)

    def wait(self, estimate: int) -> None:
        estimate = min(estimate, self.tpm)
        while self._used(self.clock()) + estimate > self.tpm:
            oldest = self.events[0][0]
            self.sleep(max(0.5, 60 - (self.clock() - oldest)))

    def record(self, tokens: int) -> None:
        self.events.append((self.clock(), tokens))


class GroqLLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        reasoning_effort: str = "low",
        json_mode: bool = False,
        tpm: int | None = None,
    ):
        from groq import Groq

        self.client = Groq(api_key=api_key, max_retries=6)
        self.model, self.temperature = model, temperature
        # reasoning_effort only applies to reasoning models (gpt-oss family)
        self.extra: dict = {"reasoning_effort": reasoning_effort} if "gpt-oss" in model else {}
        if json_mode:
            self.extra["response_format"] = {"type": "json_object"}
        self.limiter = TokenRateLimiter(tpm) if tpm else None
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def complete(self, system: str, user: str) -> str:
        if self.limiter:  # rough estimate: ~4 chars/token in, plus room for the reply
            self.limiter.wait((len(system) + len(user)) // 4 + 1200)
        r = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,  # deterministic-as-possible for a legal QA tool
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **self.extra,
        )
        u = r.usage
        if u:
            self.usage["prompt_tokens"] += u.prompt_tokens
            self.usage["completion_tokens"] += u.completion_tokens
            if self.limiter:
                self.limiter.record(u.total_tokens)
        self.usage["calls"] += 1
        return r.choices[0].message.content or ""
