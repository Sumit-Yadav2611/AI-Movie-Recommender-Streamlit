# CineMatch AI — AI-Powered Movie Recommendation System

<p align="center">
  <img
    src="./cinematch-ai-banner.svg"
    alt="CineMatch AI - AI-Powered Movie Recommendation System"
    width="100%"
  />
</p>

<p align="center">
  <a href="https://www.python.org"><img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://streamlit.io"><img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://ai.google.dev"><img src="https://img.shields.io/badge/Google_Gemini-AI_Assistant-orange?style=for-the-badge&logo=google" alt="Google Gemini" /></a>
  <a href="https://www.themoviedb.org"><img src="https://img.shields.io/badge/TMDB-5000_Dataset-01B4E4?style=for-the-badge&logo=themoviedatabase&logoColor=white" alt="TMDB" /></a>
  <a href="https://scikit-learn.org"><img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" /></a>
  <a href="https://share.streamlit.io"><img src="https://img.shields.io/badge/Deploy-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit Cloud" /></a>
</p>

<p align="center">
  <strong>Live Demo:</strong> <a href="https://ai-movie-recommender-sumit.streamlit.app/">https://ai-movie-recommender-sumit.streamlit.app/</a>
</p>

---

## 🚀 Overview

**CineMatch AI** is an interactive movie discovery and recommendation web application built with **Streamlit**, **Python**, and **Google Gemini**. It combines content-based movie matching over the **TMDB 5000** dataset with natural-language preference understanding so users can browse popular titles, explore similar films, and ask an AI assistant for tailored recommendations.

---

## ✨ Key Features

### 🎬 1. Featured Movie Spotlight & Quick Actions
- **Featured Hero Banner**: Highlights a featured movie with quick access to watch options and movie details.
- **Streamlined Dark UI**: Designed for quick browsing across desktop and mobile viewports.

### 🔥 2. Popular Movies & Top-5 Similar Matches
- **Popular Titles Strip**: Browse trending and popular movies directly from the interface.
- **Content-Based Similarity**: Select a movie to discover top matching recommendations based on metadata such as genres, cast, keywords, and content similarity.

### 🤖 3. AI Movie Assistant (`gemini_service.py`)
- **Natural Language Preferences**: Describe what you are in the mood for (e.g., *"Suggest mind-bending sci-fi movies like Interstellar..."*).
- **Gemini + Dataset Matching**: Uses Google Gemini to interpret user intent and pairs preferences with real titles from the movie dataset.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Frontend & App Framework** | [Streamlit](https://streamlit.io) (`app.py`) |
| **AI & Natural Language** | [Google Gemini API](https://ai.google.dev) (`gemini_service.py`) |
| **Data & ML** | `pandas`, `numpy`, `scikit-learn`, TMDB 5000 Movies & Credits CSVs |
| **Experimentation** | Jupyter Notebook (`app.ipynb`) |
| **Deployment** | [Streamlit Community Cloud](https://share.streamlit.io) |

---

## 📁 Project Architecture

```text
AI-Movie-Recommender-Streamlit/
├── app.py                     # Main Streamlit application & UI
├── gemini_service.py          # Google Gemini integration for natural-language movie matching
├── app.ipynb                  # Data exploration, preprocessing & similarity prototyping
├── cinematch-ai-banner.svg    # Repository header banner
├── tmdb_5000_movies.csv       # TMDB 5000 movie metadata dataset
├── tmdb_5000_credits.csv      # TMDB 5000 cast & crew dataset
├── requirements.txt           # Python dependencies
└── .gitignore                 # Ignored files (.venv/, .streamlit/secrets.toml, caches)
