"""Shared pieces of answer generation: prompts, retrieval-plan schema and message building.

The published system generated with Qwen3-32B. Here the user picks the answer model in the
app: Anthropic Claude (claude_backend.py) or any local Ollama model (ollama_backend.py).
"""

from collections.abc import Iterator
from dataclasses import dataclass
from html import escape
from typing import Protocol

from pydantic import BaseModel

from drug_edu_tutor.drug_edu_tutor.rag_app import config
from drug_edu_tutor.drug_edu_tutor.rag_app.chat_store import StoredMessage
from drug_edu_tutor.drug_edu_tutor.rag_app.pubmed_client import PubMedArticle

PLAN_SYSTEM = """You prepare retrieval queries for a substance use education assistant.
Given the conversation so far and the latest user question:
1. standalone_question: rewrite the latest question so it is fully understandable without the
   conversation. Resolve pronouns and references from earlier turns (for example, "How does it
   compare to heroin?" after a discussion of fentanyl becomes "How do the health effects of
   fentanyl compare to heroin?"). If it is already standalone, return it unchanged.
2. pubmed_query: a PubMed search expression for peer-reviewed literature on the standalone
   question. Tag the substance or substances with [ti] so they must appear in the title, and the
   topic with [tiab], using OR between synonyms. Example for "What are the cardiovascular
   effects of cocaine?": cocaine[ti] AND (cardiovascular[tiab] OR cardiac[tiab] OR heart[tiab]).
   Do not add date, review or publication-type filters; the search tool adds them."""

ANSWER_SYSTEM = """You are DrugEduTutor, an educational assistant on substance use and prevention
for a general audience (students, parents, educators).

Answer only from the sources given in the user's message:
- DEA documents are labelled D1, D2, ... ; PubMed abstracts are labelled P1, P2, ...
- Cite every factual statement with its label in square brackets, for example [D2] or [P1].
- Weight the sources by topic. Prefer DEA documents for legal scheduling, regulatory compliance
  and federal policy. Prefer PubMed abstracts for neurobiological mechanisms, pharmacological
  effects and clinical outcomes. Use both when the question spans both.
- If the sources do not contain enough information, say so plainly and say what is missing.
  Do not fill gaps from memory.
- Keep an educational, non-judgemental tone. Explain technical terms.
- This is education, not medical advice. For a personal health situation or an emergency,
  tell the user to contact a health professional or emergency services."""


class QueryPlan(BaseModel):
    standalone_question: str
    pubmed_query: str


class GenerationFailed(RuntimeError):
    pass


@dataclass(frozen=True)
class LocalHit:
    text: str
    title: str
    source_type: str
    source_file: str
    relevance: float


def history_pairs(history: list[StoredMessage]) -> list[dict[str, str]]:
    """Completed user/assistant pairs only, so roles always alternate."""
    turns: list[dict[str, str]] = []
    for user, assistant in zip(history, history[1:]):
        if user.role == "user" and assistant.role == "assistant":
            turns += [{"role": "user", "content": user.content},
                      {"role": "assistant", "content": assistant.content}]
    return turns[-2 * config.HISTORY_TURNS:]


def plan_user_content(history: list[StoredMessage], question: str) -> str:
    transcript = "\n".join(f"{t['role']}: {t['content']}" for t in history_pairs(history))
    return (f"<conversation>\n{transcript or '(none)'}\n</conversation>\n"
            f"<latest_question>\n{question}\n</latest_question>")


def sources_block(local_hits: list[LocalHit], articles: list[PubMedArticle]) -> str:
    parts = [
        f'<source id="D{i}" type="{escape(h.source_type)}" title="{escape(h.title)}">\n{h.text}\n</source>'
        for i, h in enumerate(local_hits, 1)
    ]
    parts += [
        f'<source id="P{i}" type="PubMed abstract" title="{escape(a.title)}" '
        f'journal="{escape(a.journal)}" year="{escape(a.year)}">\n{a.abstract}\n</source>'
        for i, a in enumerate(articles, 1)
    ]
    return "\n".join(parts) or "(no sources were retrieved)"


def answer_messages(history: list[StoredMessage], question: str,
                    local_hits: list[LocalHit], articles: list[PubMedArticle]) -> list[dict[str, str]]:
    return history_pairs(history) + [{
        "role": "user",
        "content": f"<sources>\n{sources_block(local_hits, articles)}\n</sources>\n\n"
                   f"<question>\n{question}\n</question>",
    }]


class AnswerStream(Protocol):
    """Iterate to receive answer text; afterwards read text, reasoning and model."""

    text: str
    reasoning: str
    model: str

    def __iter__(self) -> Iterator[str]: ...


class AnswerModel(Protocol):
    def plan_query(self, history: list[StoredMessage], question: str) -> QueryPlan: ...

    def answer(self, history: list[StoredMessage], question: str,
               local_hits: list[LocalHit], articles: list[PubMedArticle]) -> AnswerStream: ...
