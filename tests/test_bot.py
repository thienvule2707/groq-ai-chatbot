from types import SimpleNamespace as NS

import pytest

from ai_chatbot.bot import MAX_PROMPT_TOKENS, MAX_TOTAL_TOKENS, ChatBot, LimitError

USAGE = NS(prompt_tokens=10, completion_tokens=5)


class FakeCompletions:
    def create(self, messages, stream=False, **_):
        if stream:  # two text chunks, then the usage-only chunk Groq sends last
            delta = lambda text: NS(choices=[NS(delta=NS(content=text))], usage=None)
            return iter([delta("Hi "), delta("there"), NS(choices=[], usage=USAGE)])
        return NS(choices=[NS(message=NS(content="SUMMARY"))], usage=USAGE)


def make_bot() -> ChatBot:
    bot = ChatBot(api_key="test")
    bot.llm = NS(chat=NS(completions=FakeCompletions()))
    return bot


def test_streams_reply_and_counts_tokens():
    bot = make_bot()
    assert "".join(bot.ask("hello")) == "Hi there"
    assert bot.messages[-1] == {"role": "assistant", "content": "Hi there"}
    assert (bot.input_tokens, bot.output_tokens) == (10, 5)


def test_summarizes_every_five_turns():
    bot = make_bot()
    for i in range(5):
        list(bot.ask(f"q{i}"))
    system, summary, *recent = bot.messages
    assert summary["content"].endswith("SUMMARY")
    assert [m["content"] for m in recent] == ["q3", "Hi there", "q4", "Hi there"]


def test_rejects_long_prompt_and_spent_budget():
    bot = make_bot()
    with pytest.raises(LimitError):
        list(bot.ask("word " * (MAX_PROMPT_TOKENS + 1)))
    bot.input_tokens = MAX_TOTAL_TOKENS + 1
    with pytest.raises(LimitError):
        list(bot.ask("hello"))
