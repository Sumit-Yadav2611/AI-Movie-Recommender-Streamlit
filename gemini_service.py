import json
import streamlit as st
from google import genai
from google.genai import types

MODEL_NAME = "gemini-3.5-flash"


def extract_movie_preferences(user_message, chat_history=None):
    """Extract structured movie preferences; do not generate movie recommendations."""
    api_key = st.secrets.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from .streamlit/secrets.toml.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60000)
    )

    history = []
    for item in (chat_history or [])[-6:]:
        role = "User" if item.get("role") == "user" else "Assistant"
        history.append(f"{role}: {item.get('content', '')}")

    prompt = f"""
You extract movie preferences for CineMatch. Return only valid JSON with exactly:
{{
  "genres": [],
  "keywords": [],
  "actors": [],
  "directors": [],
  "mood": [],
  "themes": [],
  "reference_movie": ""
}}
Use short strings in lists. Put genres in genres; descriptive concepts in keywords/themes.
If the user asks for movies similar to a named film, put that film in reference_movie.
Do not invent actors, directors, or movie titles. Do not recommend movies.
Use conversation history to understand follow-up requests.

Conversation history:
{chr(10).join(history)}

Latest user message:
{user_message}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2
        )
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    data = json.loads(response.text)
    normalized = {}
    for key in ("genres", "keywords", "actors", "directors", "mood", "themes"):
        value = data.get(key, [])
        normalized[key] = [value] if isinstance(value, str) else (value if isinstance(value, list) else [])
    reference = data.get("reference_movie", "")
    normalized["reference_movie"] = reference if isinstance(reference, str) else ""
    return normalized
