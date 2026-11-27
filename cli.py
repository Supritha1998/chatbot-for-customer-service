from chatbot import Chatbot
bot = Chatbot()
print("Bot: Hi! How can I help? (type 'quit' to exit)")
while True:
    msg = input("You: ")
    if msg.strip().lower() == "quit":
        break
    reply, info = bot.respond(msg)
    print(f"Bot: {reply}   [{info['intent']}, {info['confidence']}, {info['method']}]")
