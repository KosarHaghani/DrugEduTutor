"""A local Ollama model as the answer model, through the Ollama REST API.

To match the paper's generator, pull Qwen3-32B: `ollama pull qwen3:32b`.
"""

import json
from collections.abc import Iterator

import requests
from pydantic import ValidationError

from drug_edu_tutor.drug_edu_tutor.rag_app.chat_store import StoredMessage
from drug_edu_tutor.drug_edu_tutor.rag_app.generation import (
    ANSWER_SYSTEM, PLAN_SYSTEM, GenerationFailed, LocalHit, QueryPlan, answer_messages, plan_user_content,
)
from drug_edu_tutor.drug_edu_tutor.rag_app.pubmed_client import PubMedArticle

# Local models can take minutes to load and answer; fail fast only on connection.
TIMEOUT = (5, 900)


class OllamaUnavailable(GenerationFailed):
    pass


def _post(base_url: str, path: str, payload: dict, stream: bool = False) -> requests.Response:
    try:
        response = requests.post(f"{base_url}{path}", json=payload, stream=stream, timeout=TIMEOUT)
    except requests.ConnectionError as exc:
        raise OllamaUnavailable(f"Ollama is not running at {base_url}. Start it with `ollama serve`.") from exc
    if response.status_code == 404:
        raise OllamaUnavailable(f"Model {payload.get('model')!r} is not installed. "
                                f"Run `ollama pull {payload.get('model')}`.")
    if not response.ok:
        raise GenerationFailed(f"Ollama error {response.status_code}: {response.text[:300]}")
    return response


def list_chat_models(base_url: str) -> list[str]:
    """Installed models, without embedding-only models."""
    try:
        tags = requests.get(f"{base_url}/api/tags", timeout=5).json()["models"]
    except (requests.RequestException, KeyError, ValueError) as exc:
        raise OllamaUnavailable(f"Ollama is not running at {base_url}. Start it with `ollama serve`.") from exc
    return sorted(m["name"] for m in tags if "embed" not in m["name"])


class OllamaAnswerStream:
    def __init__(self, base_url: str, model: str, think: bool, messages: list[dict[str, str]]) -> None:
        self._base_url = base_url
        self._model = model
        self._think = think
        self._messages = messages
        self.text = ""
        self.reasoning = ""
        self.model = ""

    def __iter__(self) -> Iterator[str]:
        payload = {"model": self._model, "stream": True,
                   "messages": [{"role": "system", "content": ANSWER_SYSTEM}, *self._messages]}
        if self._think:
            payload["think"] = True
        text, reasoning = [], []
        with _post(self._base_url, "/api/chat", payload, stream=True) as response:
            for line in response.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise GenerationFailed(f"Ollama error: {chunk['error']}")
                message = chunk.get("message", {})
                if message.get("thinking"):
                    reasoning.append(message["thinking"])
                if message.get("content"):
                    text.append(message["content"])
                    yield message["content"]
        self.text = "".join(text)
        self.reasoning = "".join(reasoning)
        self.model = f"{self._model} (Ollama)"


class OllamaAnswerModel:
    def __init__(self, base_url: str, model: str) -> None:
        self._base_url = base_url
        self._model = model
        capabilities = _post(base_url, "/api/show", {"model": model}).json().get("capabilities", [])
        if "completion" not in capabilities:
            raise GenerationFailed(f"{model} cannot generate text (capabilities: {', '.join(capabilities)}).")
        self._thinks = "thinking" in capabilities

    def plan_query(self, history: list[StoredMessage], question: str) -> QueryPlan:
        payload = {
            "model": self._model, "stream": False, "format": QueryPlan.model_json_schema(),
            "messages": [{"role": "system", "content": PLAN_SYSTEM},
                         {"role": "user", "content": plan_user_content(history, question)}],
        }
        if self._thinks:
            payload["think"] = False
        content = _post(self._base_url, "/api/chat", payload).json()["message"]["content"]
        try:
            return QueryPlan.model_validate_json(content)
        except ValidationError as exc:
            raise GenerationFailed(f"{self._model} returned an invalid retrieval plan: {content[:200]}") from exc

    def answer(self, history: list[StoredMessage], question: str,
               local_hits: list[LocalHit], articles: list[PubMedArticle]) -> OllamaAnswerStream:
        return OllamaAnswerStream(self._base_url, self._model, self._thinks,
                                  answer_messages(history, question, local_hits, articles))
