"""Neon: a small chatbot on top of Groq's OpenAI-compatible API."""

import os
from collections.abc import Iterator

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = (
    "You are a helpful assistant. Your name is Neon. "
    "Introduce yourself in the first message. Give short and helpful answers."
)
SUMMARY_PROMPT = "Summarize these messages concisely, keeping key facts and decisions."

SUMMARIZE_EVERY = 5  # turns between summaries
KEEP_RECENT = 4  # messages kept verbatim after a summary (last 2 exchanges)
MAX_PROMPT_TOKENS = 1000
MAX_TOTAL_TOKENS = 30_000
USD_PER_M_INPUT, USD_PER_M_OUTPUT = 0.05, 0.08

_encoding = tiktoken.get_encoding("cl100k_base")


class LimitError(Exception):
    """The prompt or the token budget is over its limit."""


class ChatBot:
    def __init__(self, api_key: str | None = None, base_url: str = GROQ_BASE_URL):
        self.llm = OpenAI(
            api_key=api_key or os.getenv("GROQ_API_KEY"), base_url=base_url
        )
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.turns = 0
        self.input_tokens = 0
        self.output_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return (
            self.input_tokens * USD_PER_M_INPUT + self.output_tokens * USD_PER_M_OUTPUT
        ) / 1_000_000

    def ask(self, message: str) -> Iterator[str]:
        """Stream Neon's reply piece by piece."""
        if self.total_tokens > MAX_TOTAL_TOKENS:
            raise LimitError("You exceeded the limit use for today.")
        if len(_encoding.encode(message)) > MAX_PROMPT_TOKENS:
            raise LimitError(
                "Your prompt exceeded limit length. Please try a shorter prompt."
            )

        self.messages.append({"role": "user", "content": message})
        stream = self.llm.chat.completions.create(
            model=MODEL,
            messages=self.messages,
            stream=True,
            stream_options={
                "include_usage": True
            },  # usage arrives in a final chunk with no choices
        )

        answer = ""
        for chunk in stream:
            if chunk.usage:
                self._track(chunk.usage)
            if chunk.choices and (delta := chunk.choices[0].delta.content):
                answer += delta
                yield delta

        self.messages.append({"role": "assistant", "content": answer})
        self.turns += 1
        if self.turns % SUMMARIZE_EVERY == 0:
            self._summarize()

    def _summarize(self) -> None:
        """Fold everything but the latest messages into one summary to keep the context short."""
        system, *history = self.messages
        older, recent = history[:-KEEP_RECENT], history[-KEEP_RECENT:]
        response = self.llm.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SUMMARY_PROMPT}, *older],
        )
        self._track(response.usage)
        summary = {
            "role": "system",
            "content": f"Summary of the earlier conversation: {response.choices[0].message.content}",
        }
        self.messages = [system, summary, *recent]

    def _track(self, usage) -> None:
        self.input_tokens += usage.prompt_tokens
        self.output_tokens += usage.completion_tokens
