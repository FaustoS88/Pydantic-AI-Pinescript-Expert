"""
Streamlit UI for the Pine Script Expert Agent — Pydantic AI v2.

The message history carries both user and assistant messages, so the model
sees its own earlier answers in multi-turn chats.
"""

import asyncio
import logging
import os
import pickle
from collections.abc import Callable
from pathlib import Path

import streamlit as st
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from agent import references, run_agent
from db import database_connect, validate_schema
from pinescript_expert.config import configured_key
from validation import status_line

# the agent's steps and errors go to the terminal log
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

current_dir = Path(__file__).parent

HISTORY_FILE = os.path.join(current_dir, "chat_history.pkl")


# ---------------------------------------------------------------------------
# Chat history persistence (pickle)
# ---------------------------------------------------------------------------


def load_chat_history() -> list[dict]:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            st.error(f"Error loading chat history: {e}")
    return []


def save_chat_history(messages: list[dict]) -> None:
    try:
        with open(HISTORY_FILE, "wb") as f:
            pickle.dump(messages, f)
    except Exception as e:
        st.error(f"Error saving chat history: {e}")


# ---------------------------------------------------------------------------
# Chat history → model messages: ModelRequest for user turns,
# ModelResponse for assistant turns
# ---------------------------------------------------------------------------


def build_message_history(messages: list[dict]) -> list:
    """Convert Streamlit chat dicts to Pydantic AI model messages."""
    model_messages = []
    for msg in messages:
        if msg["role"] == "user":
            model_messages.append(ModelRequest(parts=[UserPromptPart(content=msg["content"])]))
        elif msg["role"] == "assistant":
            model_messages.append(ModelResponse(parts=[TextPart(content=msg["content"])]))
    return model_messages


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(page_title="PineScript Expert", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .stChatMessage { padding: 0.5rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = load_chat_history()


# ---------------------------------------------------------------------------
# Setup verification
# ---------------------------------------------------------------------------


async def verify_setup():
    if not configured_key("OPENAI_API_KEY"):
        st.sidebar.error("⚠️ OpenAI API key not configured.")
        return False, 0

    try:
        async with database_connect() as pool:
            if await validate_schema(pool):
                doc_count = await pool.fetchval("SELECT COUNT(*) FROM pinescript_docs")
                return True, doc_count
            st.sidebar.error("⚠️ Database schema invalid.")
            return False, 0
    except Exception as e:
        st.sidebar.error(f"⚠️ Database connection error: {e}")
        return False, 0


# ---------------------------------------------------------------------------
# Query processing — the full history (user + assistant) goes to the model
# ---------------------------------------------------------------------------


async def process_query(prompt: str, history: list[dict], on_status: Callable[[str], None]):
    model_history = build_message_history(history) if history else None

    with st.spinner("Generating response..."):
        result = await run_agent(prompt, message_history=model_history, on_status=on_status)
    if result is None:
        raise RuntimeError("no response from the agent (details in the terminal log)")
    return result.output, references(result)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Status")
setup_ok, doc_count = asyncio.run(verify_setup())

if setup_ok:
    st.sidebar.success(f"✅ Database connected with {doc_count} documents")
    st.sidebar.success("✅ OpenAI API key configured")
else:
    st.sidebar.warning("⚠️ Setup incomplete. Check errors above.")

if configured_key("OPENROUTER_API_KEY"):
    st.sidebar.success("✅ Using OpenRouter for queries")
else:
    st.sidebar.info("Using OpenAI for queries (no OpenRouter key found)")

if st.sidebar.button("Clear Chat History"):
    st.session_state.messages = []
    save_chat_history([])
    st.sidebar.success("Chat history cleared!")

st.sidebar.markdown("### Example Queries")
examples = [
    "How do I create a moving average crossover strategy?",
    "How to calculate RSI in Pine Script?",
    "What's the difference between series and simple variables?",
    "How to plot markers on my chart?",
    "Explain Pine Script arrays and matrices",
]

example_prompt = None
for i, example in enumerate(examples):
    if st.sidebar.button(f"{i + 1}. {example}"[:40] + "..."):
        example_prompt = example


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("PineScript Expert")
st.markdown("Ask questions about Pine Script programming for TradingView")

# Render existing conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "snippets" in message:
            st.caption(f"Retrieved {message['snippets']} document references")
        if message.get("validation"):
            st.caption(message["validation"])

# Handle new user input, typed or from an example button
if prompt := st.chat_input("Ask about Pine Script") or example_prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    save_chat_history(st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Thinking...")

        try:
            # Pass ALL previous messages (user + assistant) for context
            previous = st.session_state.messages[:-1]
            response, snippets = asyncio.run(
                process_query(prompt, previous, on_status=placeholder.markdown)
            )

            placeholder.markdown(response)
            st.caption(f"Retrieved {snippets} document references")
            if validation := status_line(response):
                st.caption(validation)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response,
                    "snippets": snippets,
                    "validation": validation,
                }
            )
            save_chat_history(st.session_state.messages)

        except Exception as e:
            placeholder.markdown(f"Error: {e}")
            st.session_state.messages.append(
                {"role": "assistant", "content": f"Error: {e}", "snippets": 0}
            )
            save_chat_history(st.session_state.messages)
