import os
from dotenv import load_dotenv
load_dotenv()

from git import List
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY environment variable not set. Please set it in your .env file.")

model = init_chat_model(
    model="llama-3.1-8b-instant",
    model_provider="groq",
    temperature=0.7
)

print("Choose your AI mode")
print("press 1 for humorous mode 😂")
print("press 2 for sad mode😢")
print("press 3 for professional mode 💼")
print("press 4 for angry mode😠")
print("press 5 for helpful mode🤝")

choice = int(input("Enter your choice:- "))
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
    print("Invalid choice, defaulting to helpful mode. Please choose a number between 1 and 5.")

#Creating a list to store the conversation history between the user and the chatbot.
Messages : List[BaseMessage] = [
    SystemMessage(content=mode)
]

print("------------------------------Welcome to Groq AI Chatbot------------------------------")
print("How can I assist you today?")
while True:
    prompt=input("You: ").strip()
    if not prompt:
        continue
    if prompt=="0":
        print("Thanks for using Groq AI Chatbot. Goodbye!")
        break
    Messages.append(HumanMessage(content=prompt))     
    try:
        response = model.invoke(Messages)
    except Exception as e:
        print(f"Error: {e}. Try again!")
        continue
    Messages.append(AIMessage(content=response.content))
    print("Groq AI:",response.content)
print("\n--- Conversation History ---")
print(Messages)