"""Streamlit chat interface for DrugEduTutor.

Run from the repository root:
    uv run streamlit run drug_edu_tutor/drug_edu_tutor/rag_app/app.py
"""

from dataclasses import asdict, dataclass

import anthropic
import streamlit as st

from drug_edu_tutor.drug_edu_tutor.rag_app import config
from drug_edu_tutor.drug_edu_tutor.rag_app.chat_store import ChatStore, StoredMessage
from drug_edu_tutor.drug_edu_tutor.rag_app.claude_backend import ClaudeAnswerModel
from drug_edu_tutor.drug_edu_tutor.rag_app.generation import AnswerModel, GenerationFailed, LocalHit
from drug_edu_tutor.drug_edu_tutor.rag_app.ollama_backend import (
    OllamaAnswerModel, OllamaUnavailable, list_chat_models,
)
from drug_edu_tutor.drug_edu_tutor.rag_app.pubmed_client import PubMedUnavailable, search_pubmed
from drug_edu_tutor.drug_edu_tutor.rag_app.vector_store import IndexModelMismatch, open_store_for_queries

st.set_page_config(page_title="DrugEduTutor", page_icon="💊", layout="wide")


@st.cache_resource
def _store():
    return open_store_for_queries()


@st.cache_resource
def _chat_store() -> ChatStore:
    return ChatStore(config.CHAT_DB_PATH)


def _count(directory) -> int:
    return len(list(directory.glob("*.md")))


CLAUDE = "Anthropic Claude (API key)"
OLLAMA = "Ollama (local model, no key)"


@dataclass(frozen=True)
class ModelChoice:
    provider: str
    model: str
    api_key: str

    @property
    def missing(self) -> str:
        """What the user still has to enter before asking, or an empty string."""
        if not self.model:
            return "Choose an answer model in the sidebar to ask questions."
        if self.provider == CLAUDE and not self.api_key:
            return "Enter your Anthropic API key in the sidebar to ask questions."
        return ""

    def build(self) -> AnswerModel:
        if self.provider == CLAUDE:
            return ClaudeAnswerModel(self.api_key, self.model)
        return OllamaAnswerModel(config.OLLAMA_BASE_URL, self.model)


def _claude_settings() -> ModelChoice:
    model = st.selectbox("Claude model", list(config.CLAUDE_MODELS),
                         format_func=lambda m: f"{config.CLAUDE_MODELS[m]} ({m})")
    api_key = st.text_input("Anthropic API key", type="password",
                            help="Create one at https://platform.claude.com/settings/keys. "
                                 "It is kept in memory for this session and never saved.")
    return ModelChoice(CLAUDE, model, api_key.strip())


def _ollama_settings() -> ModelChoice:
    try:
        installed = list_chat_models(config.OLLAMA_BASE_URL)
    except OllamaUnavailable as exc:
        st.warning(str(exc))
        installed = []
    picked = st.selectbox("Installed model", installed, index=None,
                          placeholder="Choose a model" if installed else "No models found")
    typed = st.text_input("Or type a model name", placeholder="e.g. qwen3:32b",
                          help="Any model from https://ollama.com/library. Install it first "
                               "with `ollama pull <name>`. The paper used qwen3:32b.")
    return ModelChoice(OLLAMA, typed.strip() or picked or "", "")


def _model_settings() -> ModelChoice:
    """Provider and model picker. An API key stays in this browser session only."""
    st.header("Model")
    provider = st.radio("Answer model from", [CLAUDE, OLLAMA])
    choice = _claude_settings() if provider == CLAUDE else _ollama_settings()
    st.caption(f"Embeddings: `{config.EMBED_MODEL}` via Ollama")
    return choice


def _sidebar(chats: ChatStore) -> ModelChoice:
    with st.sidebar:
        choice = _model_settings()

        st.header("Data sources")
        for directory, label in config.CORPUS_DIRS.items():
            st.markdown(f"- **{label}s**: {_count(directory)}")
        st.markdown("- **PubMed**: live search, abstracts only")

        st.header("Conversations")
        if st.button("New conversation", use_container_width=True):
            st.session_state.session_id = None
        for session in chats.sessions():
            if st.button(session.title, key=session.id, use_container_width=True):
                st.session_state.session_id = session.id
    return choice


def _show_details(message: StoredMessage) -> None:
    if message.reasoning:
        with st.expander("Reasoning"):
            st.markdown(message.reasoning)
    local, pubmed = message.sources.get("local", []), message.sources.get("pubmed", [])
    if local or pubmed or message.sources.get("pubmed_error"):
        with st.expander("Sources"):
            for i, hit in enumerate(local, 1):
                st.markdown(f"**D{i}** · {hit['source_type']} · *{hit['title']}* · "
                            f"relevance {hit['relevance']:.0%}")
                st.caption(hit["text"][:400] + ("…" if len(hit["text"]) > 400 else ""))
            for i, art in enumerate(pubmed, 1):
                st.markdown(f"**P{i}** · [{art['title']}]({art['url']}) · {art['journal']} {art['year']}")
                st.caption(art["publication_types"])
            if message.sources.get("pubmed_error"):
                st.warning(f"PubMed was unavailable: {message.sources['pubmed_error']}")
    if message.model:
        st.caption(f"Answered by {message.model}")


def _retrieve(answer_model: AnswerModel, question: str, history: list[StoredMessage]):
    plan = answer_model.plan_query(history, question)
    hits = [
        LocalHit(doc.page_content, doc.metadata["title"], doc.metadata["source_type"],
                 doc.metadata["source_file"], score)
        for doc, score in _store().similarity_search_with_relevance_scores(
            plan.standalone_question, k=config.LOCAL_TOP_K)
    ]
    try:
        articles, pubmed_error = search_pubmed(plan.pubmed_query, config.PUBMED_MAX_RESULTS), ""
    except PubMedUnavailable as exc:
        articles, pubmed_error = [], str(exc)
    return plan, hits, articles, pubmed_error


def main() -> None:
    chats = _chat_store()
    st.session_state.setdefault("session_id", None)
    choice = _sidebar(chats)

    st.title("DrugEduTutor")
    st.caption("Ask about substances, their effects, risks, prevention and drug policy. "
               "Education only, not medical advice.")

    try:
        _store()
    except IndexModelMismatch as exc:
        st.error(str(exc))
        st.stop()

    session_id = st.session_state.session_id
    history = chats.messages(session_id) if session_id else []
    for message in history:
        with st.chat_message(message.role):
            st.markdown(message.content)
            if message.role == "assistant":
                _show_details(message)

    if choice.missing:
        st.info(choice.missing)
    question = st.chat_input("Ask a question, e.g. What are the cardiovascular effects of cocaine?",
                             disabled=bool(choice.missing))
    if not question:
        return

    if session_id is None:
        session_id = chats.create_session(question)
        st.session_state.session_id = session_id
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            answer_model = choice.build()
            with st.status("Searching DEA documents and PubMed…") as status:
                plan, hits, articles, pubmed_error = _retrieve(answer_model, question, history)
                status.update(label=f"Searched for: {plan.standalone_question}", state="complete")
            answer = answer_model.answer(history, plan.standalone_question, hits, articles)
            st.write_stream(answer)
        except anthropic.AuthenticationError:
            st.error("The API key was rejected. Check it in the sidebar.")
            return
        except anthropic.NotFoundError:
            st.error(f"Model {choice.model} is not available for this API key.")
            return
        except (GenerationFailed, anthropic.APIError) as exc:
            st.error(f"No answer: {exc}")
            return

        reply = StoredMessage(
            role="assistant", content=answer.text, reasoning=answer.reasoning, model=answer.model,
            sources={"local": [asdict(h) for h in hits], "pubmed": [asdict(a) for a in articles],
                     "pubmed_error": pubmed_error, "standalone_question": plan.standalone_question},
        )
        chats.add_message(session_id, StoredMessage(role="user", content=question))
        chats.add_message(session_id, reply)
        _show_details(reply)
    st.rerun()


main()
