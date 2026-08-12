import os
from typing import List
from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage

if not os.getenv("MISTRAL_API_KEY"):
    raise ValueError("MISTRAL_API_KEY environment variable not set. Please set it in your .env file.")

model = ChatMistralAI(
    model_name="mistral-large-latest",
    temperature=0.9
)

print("Choose your AI mode")
print("press 1 for humorous mode 😂")
print("press 2 for sad mode😢")
print("press 3 for professional mode 💼")
print("press 4 for angry mode😠")
print("press 5 for helpful mode🤝")

try:
    choice = int(input("Enter your choice:- "))
except ValueError:
    print("Please enter a number between 1 and 5.")
    exit()

if choice==1:
    mode="You are a humorous AI model."
elif choice==2:
    mode="You are a sad AI model"
elif choice==3:
    mode="You are a professional AI model"
elif choice==4:
    mode="You are a angry and sarcastic AI model"
elif choice==5:
    mode="You are a helpful and practical AI model"
else:
    mode = "You are a helpful and practical AI model"
    print("Invalid choice, defaulting to helpful mode.")

messages : List[BaseMessage] = [
    SystemMessage(content=mode)
]
print("------------------------------Welcome to Groq AI Chatbot------------------------------ ")
print("How can I assist you today?")
while True:
    user_prompt = input("User: ").strip()
    if not user_prompt:
        continue
    if user_prompt.lower() == "quit":
        print("Thanks for using Mistral AI Chatbot. Goodbye!")
        break
    messages.append(HumanMessage(content=user_prompt))
    try:
        response = model.invoke(messages)
    except Exception as e:
        print(f"Error: {e}. Try again!")
        continue
    messages.append(AIMessage(content=response.content))
    print("MistralAI:",response.content)
print("\n--- Conversation History ---")
print(messages)