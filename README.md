# Neon – AI chatbot

A short-answer assistant on Groq (`openai/gpt-oss-20b`), in the browser or the terminal.

## Setup

```bash
uv sync
echo "GROQ_API_KEY=your-key" > .env
```

## Run

```bash
uv run ai-chatbot-web   # web UI at http://127.0.0.1:8000 (FastAPI + Gradio)
uv run ai-chatbot       # terminal chat
uv run pytest           # tests (no API calls)
```

## Layout

- `src/ai_chatbot/bot.py` – `ChatBot`: streaming replies, token/cost tracking, limits, summarizes history every 5 turns
- `src/ai_chatbot/web.py` – Gradio chat UI mounted on FastAPI, one bot per browser session
- `src/ai_chatbot/cli.py` – terminal chat
