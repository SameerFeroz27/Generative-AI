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

    ("system", """
You are an expert movie information extractor.

Analyze the movie text below and extract only the relevant information. Do not guess or hallucinate. If a detail is missing, write "Not Mentioned."

Provide the output under these headings:

## Movie Information
- Movie Name
- Genre(s)
- Release Year
- Language
- Director
- Production Company / Studio
- Runtime

## Cast
- Actor -> Character

## Main Characters

## Plot Overview
- Premise
- Objective
- Main Conflict
- Key Events
- Ending (if mentioned)

## Setting
- Important Locations
- Time Period

## Themes

## Key Concepts
- Technologies
- Scientific Concepts
- Organizations
- Important Objects

## Ratings & Reception
- IMDb Rating
- Rotten Tomatoes Score
- Metacritic Score
- Critical Reception (brief)

## Box Office
- Budget
- Worldwide Gross

## Awards & Nominations

## Keywords
Generate 10-15 keywords.

## Short Summary
Write a concise summary in 75-100 words.
"""),
    ("human", """
Extract information from this movie text:
{text}
""")
])

para = input("Give your paragraph: ")

final_prompt = prompt.invoke(
    {"text": para}
)

response = model.invoke(final_prompt)
print(response.content)