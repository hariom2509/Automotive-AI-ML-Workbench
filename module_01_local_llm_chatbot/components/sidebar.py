"""Sidebar controls for the Streamlit chatbot."""

import streamlit as st

from module_01_local_llm_chatbot.config import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, DEFAULT_TEMP
from module_01_local_llm_chatbot.inference import OllamaConnectionError, check_connection, list_models


def render_sidebar() -> None:
    """Render model settings, connection status, and conversation controls."""
    with st.sidebar:
        st.markdown("### 🟢 Local Inference – Ollama")

        is_connected = check_connection()
        if is_connected:
            st.success("Ollama server connected")
        else:
            st.error("Ollama server unreachable (http://localhost:11434)")

        available_models = [DEFAULT_MODEL]
        if is_connected:
            try:
                fetched = list_models()
                if fetched:
                    available_models = fetched
            except OllamaConnectionError:
                pass

        current_model = st.session_state.get("model", DEFAULT_MODEL)
        if current_model not in available_models:
            available_models.insert(0, current_model)

        st.session_state.model = st.selectbox(
            "Model",
            options=available_models,
            index=available_models.index(current_model),
        )

        st.session_state.temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.get("temperature", DEFAULT_TEMP)),
            step=0.05,
        )

        st.session_state.max_tokens = st.slider(
            "Max Tokens",
            min_value=64,
            max_value=2048,
            value=int(st.session_state.get("max_tokens", DEFAULT_MAX_TOKENS)),
            step=64,
        )

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

