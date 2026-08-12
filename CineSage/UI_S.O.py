import os
import json
import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI

load_dotenv()

# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="CineRage — Structured Movie Extractor",
    page_icon="🎬",
    layout="centered"
)

# ---------------------------------------------------------
# Schema — expanded for a more complete, accurate extraction
# ---------------------------------------------------------
class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    language: Optional[str]
    country: Optional[str]
    runtime_minutes: Optional[int] = Field(default=None, description="Runtime in minutes")
    rating: Optional[float]
    budget: Optional[str] = Field(default=None, description="Budget as stated in text, e.g. '$165 million'")
    box_office: Optional[str] = Field(default=None, description="Worldwide gross as stated in text")
    awards: List[str] = Field(default_factory=list, description="Awards or nominations mentioned")
    keywords: List[str] = Field(default_factory=list, description="5-10 relevant keywords")
    summary: str

# ---------------------------------------------------------
# Model, parser, prompt (cached — built once per session)
# ---------------------------------------------------------
@st.cache_resource
def get_model():
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        st.error("MISTRAL_API_KEY not found. Add it to your .env file and restart the app.")
        st.stop()
    return ChatMistralAI(
        model="mistral-large-latest",
        temperature=0.67
    )

@st.cache_resource
def get_parser():
    return PydanticOutputParser(pydantic_object=Movie)

@st.cache_resource
def get_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", """
You are an expert movie information extractor.

Extract movie information strictly from the text provided. Do not guess or hallucinate any detail. If a field is not present in the text, leave it null (or an empty list for list fields).

Respond ONLY in the JSON format described below. Do not include any extra text, preamble, or markdown formatting.

{format_instructions}
"""),
        ("human", "{paragraph}")
    ])

model = get_model()
parser = get_parser()
prompt = get_prompt()

# ---------------------------------------------------------
# Helper — display value or fallback, no truncation
# ---------------------------------------------------------
def show(value):
    if value is None or value == "" or value == []:
        return "not mentioned"
    if isinstance(value, list):
        return ", ".join(value)
    return str(value)

# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------
if "movie" not in st.session_state:
    st.session_state.movie = None

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("🎬 CineRage")
st.caption("structured movie extraction — powered by Mistral + Pydantic")

st.divider()

# ---------------------------------------------------------
# Input
# ---------------------------------------------------------
para = st.text_area(
    "movie text",
    height=200,
    placeholder="Paste a movie synopsis, plot summary, or review here..."
)

col1, col2 = st.columns([1, 4])
with col1:
    extract_clicked = st.button("extract", type="primary", use_container_width=True)

# ---------------------------------------------------------
# Extraction logic
# ---------------------------------------------------------
if extract_clicked:
    if not para.strip():
        st.warning("Please paste some movie text before extracting.")
    else:
        with st.spinner("Extracting structured data..."):
            try:
                final_prompt = prompt.invoke({
                    "paragraph": para,
                    "format_instructions": parser.get_format_instructions()
                })
                response = model.invoke(final_prompt)
                st.session_state.movie = parser.parse(response.content)
            except Exception as e:
                st.error(f"Could not extract structured data: {e}")
                st.session_state.movie = None

# ---------------------------------------------------------
# Output — only render fields that actually have data
# ---------------------------------------------------------
def is_empty(value):
    return value is None or value == "" or value == []

if st.session_state.movie:
    movie = st.session_state.movie
    st.divider()

    st.subheader(movie.title)

    # Short stat-style fields, grouped 3 per row, empty ones skipped
    stat_fields = [
        ("release year", movie.release_year),
        ("rating", movie.rating),
        ("runtime", f"{movie.runtime_minutes} min" if movie.runtime_minutes else None),
        ("director", movie.director),
        ("language", movie.language),
        ("country", movie.country),
    ]
    stat_fields = [(label, val) for label, val in stat_fields if not is_empty(val)]

    for i in range(0, len(stat_fields), 3):
        row = st.columns(3)
        for col, (label, val) in zip(row, stat_fields[i:i + 3]):
            with col:
                st.caption(label)
                st.write(val)

    # Full-width fields, only shown if present
    full_width_fields = [
        ("genre", movie.genre),
        ("cast", movie.cast),
        ("budget", movie.budget),
        ("box office", movie.box_office),
        ("awards", movie.awards),
        ("keywords", movie.keywords),
    ]
    for label, val in full_width_fields:
        if not is_empty(val):
            st.caption(label)
            st.write(show(val))

    st.caption("summary")
    st.write(movie.summary)

    # Build a clean dict with only the fields that actually have data
    full_dict = movie.model_dump()
    clean_dict = {k: v for k, v in full_dict.items() if not is_empty(v)}
    clean_json = json.dumps(clean_dict, indent=2)

    with st.expander("raw json"):
        st.code(clean_json, language="json")

    st.download_button(
        label="download json",
        data=clean_json,
        file_name="movie_data.json",
        mime="application/json"
    )