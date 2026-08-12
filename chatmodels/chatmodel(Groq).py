#init_chat_model method to connect to Groq AI and generate a response based on a prompt.
import os

from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

load_dotenv()

# 2. Initialize the model
model = init_chat_model(
    model="llama-3.1-8b-instant",
    model_provider="groq"
)

# 3. Test it
response = model.invoke("Explain Generative AI in simple terms.")
print(response.content)
