"""Step 6 — Web chat (Streamlit MVP).

Run: streamlit run src/ragout/app.py

Sidebar: system picker [dnd-5e], k slider, API-key field, provider picker.
Main: chat + "Show retrieved chunks" expander.
"""

from __future__ import annotations

# TODO (Крок 6, після retrieve + llm готові):
#  1) import streamlit as st; from .retrieve import search; from .llm import ...
#  2) st.sidebar: selectbox system, slider k, text_input API key (type="password"),
#     selectbox provider [gemini, groq]
#  3) chat loop: st.chat_input -> search() -> answer() -> st.write + sources
#  4) st.expander("Знайдені чанки") з текстом і сторінками


def main() -> None:
    raise NotImplementedError("Реалізуй мене на Кроці 6 — після retrieve і llm")


if __name__ == "__main__":
    main()
