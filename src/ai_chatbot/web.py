"""Neon on the web: a Gradio chat UI served by FastAPI."""

import gradio as gr
import uvicorn
from fastapi import FastAPI

from ai_chatbot.bot import ChatBot, LimitError


def respond(message: str, history: list, bot: ChatBot):
    reply = ""
    try:
        for delta in bot.ask(message):
            reply += delta
            yield reply
    except LimitError as error:
        yield f"⚠️ {error}"  # a reply, not gr.Error, so the chat history stays on screen


with gr.Blocks(title="Neon") as demo:
    bot = gr.State(ChatBot)  # a callable gives every browser session its own bot
    chat = gr.ChatInterface(
        respond,
        additional_inputs=[bot],
        title="⚡ Neon",
        description="Your friendly AI assistant. Ask me anything!",
        examples=[["Who are you?"], ["Tell me a joke"], ["What is FastAPI?"]],
        chatbot=gr.Chatbot(placeholder="**Hi, I'm Neon.** How can I help you today?", height="70vh"),
    )
    chat.chatbot.clear(ChatBot, outputs=bot)  # clearing the chat also clears Neon's memory

app = gr.mount_gradio_app(FastAPI(title="Neon Chatbot"), demo, path="/", theme=gr.themes.Soft(primary_hue="violet"))


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
