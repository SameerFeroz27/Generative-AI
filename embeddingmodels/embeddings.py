#Accessing the MistralAI embeddings model using LangChain's MistralAIEmbeddings class, and acessing the MistralAI api key
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

#Basic usage of the MistralAI embeddings model
embeddings = MistralAIEmbeddings(
        model="mistral-embed-2312"
)

#Embedding a single document(A simple text string) using embed_query method
vector=embeddings.embed_query("Explain agentic AI in simple terms.")

print(vector)