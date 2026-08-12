import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

load_dotenv()

# ---------------------------------------------------------
# Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="CineRage — Movie Info Extractor",
    page_icon="🎬",
    layout="wide"
)

# ---------------------------------------------------------
# Model + Prompt (cached so they're built once, not on every rerun)
# ---------------------------------------------------------
@st.cache_resource
def get_model():
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        st.error("MISTRAL_API_KEY not found. Add it to your .env file and restart the app.")
        st.stop()
    return ChatMistralAI(
        model="mistral-large-latest",
        temperature=0.8
    )

@st.cache_resource
def get_prompt():
    return ChatPromptTemplate.from_messages([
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

model = get_model()
prompt = get_prompt()

# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "movie_text" not in st.session_state:
    st.session_state.movie_text = ""

SAMPLE_TEXT = (
    "Interstellar (2014), directed by Christopher Nolan, follows Cooper "
    "(Matthew McConaughey), a former NASA pilot who joins a mission through "
    "a wormhole near Saturn to find a habitable planet for humanity as Earth "
    "dies from crop blight. The film also stars Anne Hathaway and Jessica "
    "Chastain, and grossed over $700 million worldwide against a $165 "
    "million budget. It won the Academy Award for Best Visual Effects and "
    "holds an IMDb rating of 8.6/10."
)

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.write(
        "Paste any movie synopsis, review, or plot text and get a "
        "structured breakdown: cast, plot, themes, ratings, box office, "
        "and more."
    )
    st.divider()
    st.caption("Notes")
    st.write(
        "- Extraction is based only on the text you provide.\n"
        "- Fields not present in the text (e.g. real IMDb scores) will "
        "show as 'Not Mentioned' rather than being guessed."
    )
    st.divider()
    if st.button("Load sample text", use_container_width=True):
        st.session_state.movie_text = SAMPLE_TEXT
        st.rerun()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("🎬 CineRage")
st.caption("Structured movie information extraction, powered by Mistral.")

st.divider()

# ---------------------------------------------------------
# Input
# ---------------------------------------------------------
text_input = st.text_area(
    "Movie text",
    height=220,
    key="movie_text",
    placeholder="Paste a movie synopsis, plot summary, or review here..."
)

col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    extract_clicked = st.button("Extract Info", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state.movie_text = ""
    st.session_state.result = None
    st.rerun()

# ---------------------------------------------------------
# Extraction logic
# ---------------------------------------------------------
if extract_clicked:
    if not text_input.strip():
        st.warning("Please paste some movie text before extracting.")
    else:
        with st.spinner("Extracting information..."):
            try:
                final_prompt = prompt.invoke({"text": text_input})
                response = model.invoke(final_prompt)
                st.session_state.result = response.content
            except Exception as e:
                st.error(f"Something went wrong while calling the model: {e}")
                st.session_state.result = None

# ---------------------------------------------------------
# Output
# ---------------------------------------------------------
if st.session_state.result:
    st.divider()
    st.subheader("Extracted Information")

    tab1, tab2 = st.tabs(["Formatted View", "Raw Markdown"])

    with tab1:
        st.markdown(st.session_state.result)

    with tab2:
        st.code(st.session_state.result, language="markdown")

    st.download_button(
        label="Download as .md",
        data=st.session_state.result,
        file_name="extracted_movie_info.md",
        mime="text/markdown"
    )