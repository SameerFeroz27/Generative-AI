#Model class method to connect to Mistral AI and generate a response based on a prompt.
import os
from langchain_mistralai import ChatMistralAI
 
os.environ["MISTRAL_API_KEY"] = "JtqFHRaTMSiLQnFpieCqjRa9gvepzew3"

model = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0.7,
    max_tokens=20
)

print("Connecting to Mistral AI...")
response = model.invoke("write a poem on Ai.")
print("\nResponse:")
print(response.content)