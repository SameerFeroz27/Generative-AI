import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List,Optional
from langchain_core.output_parsers import PydanticOutputParser
load_dotenv() 
from langchain_mistralai import ChatMistralAI

model = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0.67
)

class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

parser=PydanticOutputParser(pydantic_object=Movie)




prompt = ChatPromptTemplate.from_messages([
    ("system","""
You are an expert movie information extractor.
Extract movie information from the text and respond ONLY in the JSON format described below. Do not include any extra text, preamble, or markdown formatting.

{format_instructions}
"""),
("human","{paragraph}")
])
para = input("Give your paragraph: ")

final_prompt = prompt.invoke({
    "paragraph": para,
    'format_instructions':parser.get_format_instructions()
})


response = model.invoke(final_prompt)
print(response.content)