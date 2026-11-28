"""Streamlit UI entry point for the BMW Local AI Chatbot."""

import sys
from pathlib import Path

# Ensure repository root is importable when launched via `streamlit run Task_1_Chatbot/app.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from Task_1_Chatbot.components.chat_ui import render_history
from Task_1_Chatbot.components.sidebar import render_sidebar
from Task_1_Chatbot.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TEMP,
    SYSTEM_PROMPT,
)
from Task_1_Chatbot.inference import OllamaConnectionError, chat_stream


@st.cache_resource
def _load_parts_tool():
    """Lazily load Task 3 PartsSimilarityTool if available."""
    try:
        from Task_3_Part_Similarity.chatbot_integration import load_default_parts_tool

        return load_default_parts_tool()
    except Exception:
        return None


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
    st.set_page_config(page_title="BMW Local AI Chatbot", layout="wide")
    _init_session_state()
    render_sidebar()

    st.title("BMW Local AI Chatbot")
    st.caption("Powered by local Ollama inference. Mention a part ID (e.g. `A12`) to find top-5 similar parts.")

    render_history(st.session_state.messages)

    user_input = st.chat_input("Ask a question or enter a part ID (e.g. A12)...")
    if not user_input:
        return

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Check Task 3 deterministic part-similarity tool before calling the LLM
    parts_tool = _load_parts_tool()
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
