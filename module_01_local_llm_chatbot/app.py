"""Streamlit UI entry point for the Automotive Parts Intelligence Assistant."""

import logging
import sys
from pathlib import Path

# Ensure repository root is importable when launched via `streamlit run module_01_local_llm_chatbot/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from module_01_local_llm_chatbot.components.chat_ui import render_history
from module_01_local_llm_chatbot.components.sidebar import render_sidebar
from module_01_local_llm_chatbot.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TEMP,
    SYSTEM_PROMPT,
)
from module_01_local_llm_chatbot.inference import OllamaConnectionError, chat_stream

logger = logging.getLogger(__name__)


@st.cache_resource
def _load_parts_tool():
    """Lazily load Task 3 PartsSimilarityTool, returning (tool, error_message)."""
    try:
        from module_03_semantic_part_similarity.chatbot_integration import load_default_parts_tool

        return load_default_parts_tool(), None
    except Exception as exc:
        logger.warning("Failed to initialize PartsSimilarityTool: %s", exc)
        return None, str(exc)


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "model" not in st.session_state:
        st.session_state.model = DEFAULT_MODEL
    if "temperature" not in st.session_state:
        st.session_state.temperature = DEFAULT_TEMP
    if "max_tokens" not in st.session_state:
        st.session_state.max_tokens = DEFAULT_MAX_TOKENS


def main() -> None:
    st.set_page_config(page_title="Automotive Parts Intelligence Assistant", layout="wide")
    _init_session_state()
    render_sidebar()

    st.title("Automotive Parts Intelligence Assistant")
    st.caption(
        "Powered by local Ollama inference. Ask a general question, request alternatives "
        "for a part, or enter a part ID directly (e.g. `A12`)."
    )

    parts_tool, parts_tool_error = _load_parts_tool()
    if parts_tool_error:
        st.warning(
            "Parts similarity service could not be initialized "
            f"({parts_tool_error}). Normal chatbot functionality is still available."
        )

    render_history(st.session_state.messages)

    user_input = st.chat_input("Ask a question, request alternatives, or enter a part ID...")
    if not user_input:
        return

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Check Task 3 deterministic part-similarity tool before calling the LLM
    tool_response = parts_tool.handle_query(user_input) if parts_tool else None

    with st.chat_message("assistant"):
        if tool_response is not None:
            st.markdown(tool_response)
            st.session_state.messages.append({"role": "assistant", "content": tool_response})
        else:
            api_messages = [{"role": "system", "content": SYSTEM_PROMPT}, *st.session_state.messages]
            try:
                with st.spinner("Generating response locally..."):
                    full_reply = st.write_stream(
                        chat_stream(
                            messages=api_messages,
                            model=st.session_state.model,
                            temperature=st.session_state.temperature,
                            max_tokens=st.session_state.max_tokens,
                        )
                    )
                st.session_state.messages.append({"role": "assistant", "content": full_reply})
            except OllamaConnectionError as exc:
                st.error(f"Local Ollama inference error: {exc}")


if __name__ == "__main__":
    main()
