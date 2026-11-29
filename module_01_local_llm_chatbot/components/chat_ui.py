"""Chat message rendering helpers for Streamlit."""

import streamlit as st


def render_message(role: str, content: str) -> None:
    """Render a single chat message bubble."""
    with st.chat_message(role):
        st.markdown(content)


def render_history(messages: list[dict[str, str]]) -> None:
    """Render all non-system messages in the conversation history."""
    for msg in messages:
        if msg.get("role") == "system":
            continue
        render_message(msg["role"], msg["content"])

