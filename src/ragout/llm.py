"""Крок 5 — LLM-провайдери (безкоштовна хмара, BYOK).

Ідея: один інтерфейс, змінна реалізація.
Користувач вставляє СВІЙ безкоштовний ключ — ти нічого не платиш.
  1) GeminiProvider (aistudio.google.com, gemini-2.5-flash-lite) — старт тут
  2) GroqProvider (console.groq.com, llama-3.3-70b-versatile) — фолбек, швидкий
  3) OllamaProvider — додаси пізніше за бажанням, решта коду не зміниться

ТВОЄ ЗАВДАННЯ: реалізувати GeminiProvider.complete() першим.
"""

from __future__ import annotations

import os

SYSTEM_PROMPT_UA = """Ти — помічник Майстра Підземель.
Відповідай ЗАВЖДИ українською.
Використовуй ТІЛЬКИ наданий CONTEXT (англійською).
Якщо відповіді нема в контексті — скажи "Не знайшов у [sourcebook]".
В кінці додай Sources: [книга, стор.].
Терміни типу Fireball, Advantage залишай англійською з перекладом в дужках.
"""


class LLMProvider:
    """Базовий інтерфейс. Усі провайдери міняються одним рядком."""

    name: str = "base"

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class GeminiProvider(LLMProvider):
    """Безкоштовний tier Google AI Studio. Старт тут."""

    name = "gemini"
    model = "gemini-2.5-flash-lite"

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        # TODO:
        #  import google.generativeai as genai
        #  genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        #  model = genai.GenerativeModel(self.model, system_instruction=system_prompt)
        #  return model.generate_content(user_prompt).text
        raise NotImplementedError("Реалізуй мене на Кроці 5")


class GroqProvider(LLMProvider):
    """Швидкий фолбек через OpenAI-сумісний API."""

    name = "groq"
    model = "llama-3.3-70b-versatile"

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        # TODO:
        #  from openai import OpenAI
        #  client = OpenAI(base_url="https://api.groq.com/openai/v1",
        #                  api_key=os.getenv("GROQ_API_KEY"))
        #  resp = client.chat.completions.create(model=self.model, messages=[
        #      {"role": "system", "content": system_prompt},
        #      {"role": "user", "content": user_prompt}])
        #  return resp.choices[0].message.content
        raise NotImplementedError("Реалізуй мене після Gemini")


def answer(query: str, contexts: list[dict], provider: LLMProvider) -> str:
    """Зібрати RAG-промпт: CONTEXT (EN чанки) + QUERY (UA) -> відповідь (UA)."""
    ctx = "\n\n---\n\n".join(
        f"[{c.get('sourcebook', '?')}, p.{c.get('page', '?')}]\n{c.get('text', '')}"
        for c in contexts
    )
    user_prompt = f"CONTEXT:\n{ctx}\n\nQUERY (українською): {query}\nВідповіси українською."
    return provider.complete(SYSTEM_PROMPT_UA, user_prompt)
