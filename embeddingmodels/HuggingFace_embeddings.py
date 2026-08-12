#Accessing the HuggingFace embeddings model using LangChain's HuggingFaceEmbeddings class, and accessing the HuggingFace api key
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

#Basic usage of the HuggingFace embeddings model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

#Embedding a document with various text strings using embed_documents method
texts=[
    "Hello my name is Sameer Feroz",
    "Now assist them with their queries",
]
vectors=embeddings.embed_documents(texts)
print(vectors)
