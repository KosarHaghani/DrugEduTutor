"""Anthropic Claude as the answer model."""

from collections.abc import Iterator

import anthropic

from drug_edu_tutor.drug_edu_tutor.rag_app import config
from drug_edu_tutor.drug_edu_tutor.rag_app.chat_store import StoredMessage
from drug_edu_tutor.drug_edu_tutor.rag_app.generation import (
    ANSWER_SYSTEM, PLAN_SYSTEM, GenerationFailed, LocalHit, QueryPlan, answer_messages, plan_user_content,
)
from drug_edu_tutor.drug_edu_tutor.rag_app.pubmed_client import PubMedArticle

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeAnswerStream:
    def __init__(self, client: anthropic.Anthropic, model: str, messages: list[dict[str, str]]) -> None:
        self._client = client
        self._model = model
        self._messages = messages
        self.text = ""
        self.reasoning = ""
        self.model = ""

    def __iter__(self) -> Iterator[str]:
        with self._client.beta.messages.stream(
            model=self._model,
            max_tokens=16000,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": config.CLAUDE_EFFORT},
            cache_control={"type": "ephemeral"},
            system=ANSWER_SYSTEM,
            messages=self._messages,
        ) as stream:
            yield from stream.text_stream
            final = stream.get_final_message()
        if final.stop_reason == "refusal":
            raise GenerationFailed("Claude declined to answer this question.")
        self.text = "".join(b.text for b in final.content if b.type == "text")
        self.reasoning = "\n\n".join(b.thinking for b in final.content if b.type == "thinking" and b.thinking)
        self.model = final.model


class ClaudeAnswerModel:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def plan_query(self, history: list[StoredMessage], question: str) -> QueryPlan:
        response = self._client.messages.parse(
            model=self._model,
            max_tokens=4000,
            output_config={"effort": "low"},
            system=PLAN_SYSTEM,
            messages=[{"role": "user", "content": plan_user_content(history, question)}],
            output_format=QueryPlan,
        )
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise GenerationFailed(f"query reformulation stopped with {response.stop_reason}")
        return response.parsed_output

    def answer(self, history: list[StoredMessage], question: str,
               local_hits: list[LocalHit], articles: list[PubMedArticle]) -> ClaudeAnswerStream:
        return ClaudeAnswerStream(self._client, self._model, answer_messages(history, question, local_hits, articles))
