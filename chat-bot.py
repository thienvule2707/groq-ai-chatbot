import os

import dotenv
import tiktoken
import time
from openai import OpenAI
from transformers import AutoTokenizer

dotenv.load_dotenv()


class ChatBot:
    def __init__(self, api_key, base_url):

        self.llm = OpenAI(api_key=api_key, base_url=base_url)
        self.model = "openai/gpt-oss-20b"

        self.messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Your name is Neon. Introduce yourself in the first message. Give a short, and helpful answers.",
            }
        ]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    def trim_messages(self, max_number=4):
        if len(self.messages) < max_number:
            return

        system_messages = [
            message for message in self.messages if message["role"] == "system"
        ]
        other_messages = [
            message for message in self.messages if message["role"] != "system"
        ]
        trim_messages = other_messages[-max_number:]
        self.messages = [*system_messages, *trim_messages]

    def sumarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [
            message for message in self.messages if message["role"] == "system"
        ]
        other_messages = [
            message for message in self.messages if message["role"] != "system"
        ]

        previous_messages, latest_messages = (
            other_messages[0 : self.iteration],
            other_messages[5:],
        )

        response = self.llm.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages concisely, keeping key facts and decisions.",
                },
                *previous_messages,
            ],
        )

        sumarized_messages = {
            "role": "system",
            "content": f"This is a summary of the five early messages: {response.choices[0].message.content}",
        }

        self.messages = [*system_messages, sumarized_messages, *latest_messages]

        print("\nSummarization was successful")

    def bot(self, message: str):

        self.messages.append({"role": "user", "content": message})

        response = self.llm.chat.completions.create(
            model=self.model, messages=self.messages, stream=True
        )

        answer = ""

        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    answer += delta
                    time.sleep(0.05)

                if chunk.usage:
                    self.total_tokens += chunk.usage.total_tokens
                    self.input_tokens += chunk.usage.prompt_tokens
                    self.output_tokens += chunk.usage.completion_tokens

        self.messages.append({"role": "assistant", "content": answer})
        self.sumarize_messages()
        return answer

    def chat(self):

        encoding = tiktoken.get_encoding("cl100k_base")

        while True:
            self.iteration += 1

            user_input = (
                input('\nAsk something (type "q" to terminate): ').strip().lower()
            )

            if user_input == "q":
                print("Goodbye")
                break
            count_token = len(encoding.encode(user_input))

            if count_token > 10:
                print("Your prompt exceeded limit length. Please try short prompt")
                continue

            self.bot(user_input)

            if self.total_tokens > 30000:
                print("You exceeded the limit use for today")
                break

    def report(self):
        for message in self.messages:
            print(message)

        print(f"Consumed tokens: {self.total_tokens}")

        print(f"${(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000}")


def main():
    api_key = os.getenv("GROQ_API_KEY")
    base_url = "https://api.groq.com/openai/v1"

    bot = ChatBot(api_key=api_key, base_url=base_url)
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
