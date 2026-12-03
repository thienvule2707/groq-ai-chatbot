"""Chat with Neon in the terminal."""

from ai_chatbot.bot import ChatBot, LimitError


def main() -> None:
    bot = ChatBot()
    while True:
        message = input('\nAsk something (type "q" to terminate): ').strip()
        if message.lower() == "q":
            print("Goodbye")
            break
        try:
            for delta in bot.ask(message):
                print(delta, end="", flush=True)
        except LimitError as error:
            print(error)

    for message in bot.messages:
        print(message)
    print(f"Consumed tokens: {bot.total_tokens}")
    print(f"Cost: ${bot.cost_usd:.6f}")


if __name__ == "__main__":
    main()
