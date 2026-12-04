import ast
import html
import requests
import re
from gemini_service import extract_movie_preferences
import pandas as pd
import streamlit as st
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -------------------- PREMIUM STYLING --------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background: radial-gradient(ellipse at top left, #20213b 0%, #10111a 42%, #0b0c12 100%);
        color: #f5f5fa;
    }
    .block-container { max-width: 1500px; padding-top: 1.2rem; padding-bottom: 3rem; }
    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent; }

    .hero {
        min-height: 370px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 34px;
        margin-bottom: 28px;
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 24px;
        background-color: #101116;
        background-size: cover;
        background-position: center 28%;
        overflow: hidden;
        box-shadow: 0 22px 70px rgba(0,0,0,.26), inset 0 1px 0 rgba(255,255,255,.05);
    }
    .hero-content { max-width: 620px; }
    .eyebrow {
        display: inline-block; padding: 7px 12px;
        border: 1px solid rgba(239,170,57,.75); border-radius: 999px;
        color: #ffc15a; text-transform: uppercase; letter-spacing: 1.5px;
        font-size: 12px; font-weight: 800; background: rgba(18,17,27,.35);
        backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    }
    .hero h1 {
        font-size: clamp(32px, 4vw, 54px); font-weight: 800; line-height: 1.1;
        margin: 16px 0; color: #fff; text-shadow: 0 2px 22px rgba(0,0,0,.72);
    }
    .hero p { color: #e1e1e7; font-size: 15px; line-height: 1.7; max-width: 520px; text-shadow: 0 1px 10px rgba(0,0,0,.75); }
    .hero-actions { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 22px; }
    .hero-link {
        display: inline-block; padding: 12px 20px; border-radius: 12px;
        background: rgba(217,148,47,.92); border: 1px solid rgba(255,213,143,.45);
        color: #111116 !important; font-weight: 800; text-decoration: none !important;
        transition: all .22s ease; box-shadow: 0 8px 25px rgba(217,148,47,.16);
    }
    .hero-link:hover { transform: translateY(-3px); background: #f0ad45; box-shadow: 0 12px 30px rgba(217,148,47,.28); }
    .hero-link.secondary {
        background: rgba(255,255,255,.075); border: 1px solid rgba(255,255,255,.42);
        color: #fff !important; backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.10), 0 8px 25px rgba(0,0,0,.12);
    }
    .hero-link.secondary:hover { background: rgba(255,255,255,.16); border-color: rgba(255,255,255,.72); }

    .section-heading { font-size: 25px; font-weight: 800; margin: 28px 0 6px; color: #f7f6ff; }
    .section-subtitle { color: #aaaec3; margin-bottom: 18px; font-size: 14px; }
    div[data-testid="stImage"] { width: 100%; }
    div[data-testid="stImage"] img {
        width: 100%; height: 285px; object-fit: cover; object-position: center;
        border-radius: 14px; border: 1px solid rgba(255,255,255,.12); background: #191a27;
        transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
    }
    div[data-testid="stImage"] img:hover { transform: translateY(-4px); border-color: rgba(255,190,89,.65); box-shadow: 0 12px 30px rgba(0,0,0,.28); }
    .poster-placeholder {
        height: 285px; display: flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg,#242438,#171725); border: 1px solid #34344b;
        border-radius: 14px; color: #b8a3ff; font-size: 40px; box-sizing: border-box;
    }
    .home-title { height: 48px; overflow: hidden; margin-top: 9px; color: #f6f4ff; font-size: 14px; font-weight: 700; line-height: 1.5; }
    .movie-title-box {
        min-height: 72px; display: flex; align-items: flex-start; padding: 12px; margin-top: 9px;
        background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.10);
        border-radius: 13px; box-sizing: border-box; overflow: hidden;
        backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    }
    .movie-title-text { color: #f4f1ff; font-size: 15px; font-weight: 700; line-height: 1.5; }
    .movie-rating { min-height: 24px; margin-top: 8px; color: #d0b34e; font-size: 14px; }
    .movie-genres { min-height: 42px; margin-top: 8px; color: #a9a6b8; font-size: 13px; line-height: 1.6; }
    .movie-watch-link a {
        display: block; text-align: center; padding: 10px 8px; margin-top: 8px;
        border-radius: 11px; background: rgba(255,255,255,.065); color: #f8f6ff !important;
        border: 1px solid rgba(255,255,255,.22); font-size: 12px; font-weight: 800;
        text-decoration: none !important; backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.08); transition: all .22s ease;
    }
    .movie-watch-link a:hover {
        transform: translateY(-2px); background: rgba(255,255,255,.15);
        border-color: rgba(255,193,90,.72); box-shadow: 0 8px 22px rgba(0,0,0,.20);
    }
    div[data-baseweb="select"] > div { background: rgba(28,29,43,.85); border: 1px solid #414258; border-radius: 12px; }

    /* Premium transparent glass effect for Streamlit buttons */
    .stButton > button {
        width: 100%; min-height: 43px; border-radius: 12px;
        color: #f8f6ff !important; font-weight: 700;
        background: rgba(255,255,255,.065) !important;
        border: 1px solid rgba(255,255,255,.22) !important;
        backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.09), 0 5px 18px rgba(0,0,0,.12);
        transition: transform .22s ease, background .22s ease, border-color .22s ease, box-shadow .22s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px); color: #fff !important;
        background: rgba(255,255,255,.14) !important;
        border-color: rgba(255,193,90,.72) !important;
        box-shadow: 0 10px 25px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.15);
    }
    .stButton > button:active { transform: translateY(0); }
    .stButton > button:focus:not(:active) { box-shadow: 0 0 0 2px rgba(255,193,90,.25); }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- TMDB API HELPERS --------------------
def get_tmdb_api_key():
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:
        return ""


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_movie_details(movie_id):
    """Fetch poster, backdrop, and overview for a TMDB movie ID."""
    api_key = get_tmdb_api_key()
    if not api_key:
        return {}
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{int(movie_id)}",
            params={"api_key": api_key},
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        poster_path = data.get("poster_path")
        backdrop_path = data.get("backdrop_path")
        return {
            "poster_url": f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else None,
            "backdrop_url": f"https://image.tmdb.org/t/p/original{backdrop_path}" if backdrop_path else None,
            "overview": data.get("overview", ""),
            "homepage": data.get("homepage", ""),
        }
    except (requests.RequestException, ValueError, TypeError):
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_watch_url(movie_id):
    """Return the TMDB legal watch-availability page for India."""
    fallback = f"https://www.themoviedb.org/movie/{int(movie_id)}/watch?locale=IN"
    api_key = get_tmdb_api_key()
    if not api_key:
        return fallback
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{int(movie_id)}/watch/providers",
            params={"api_key": api_key}, timeout=10,
        )
        response.raise_for_status()
        region = response.json().get("results", {}).get("IN", {})
        return region.get("link") or fallback
    except (requests.RequestException, ValueError, TypeError):
        return fallback


def movie_poster(movie_id):
    return fetch_movie_details(movie_id).get("poster_url")


# -------------------- LOAD DATA AND BUILD MODEL --------------------
@st.cache_data(show_spinner=False)
def load_recommender():
    movies_df = pd.read_csv("tmdb_5000_movies.csv")
    credits_df = pd.read_csv("tmdb_5000_credits.csv")
    merged = movies_df.merge(credits_df, on="title", suffixes=("", "_credits"))

    movie_id_column = "movie_id" if "movie_id" in merged.columns else "id"
    required = [movie_id_column, "title", "overview", "genres", "keywords", "cast", "crew"]
    for optional in ["vote_average", "vote_count", "release_date"]:
        if optional in merged.columns:
            required.append(optional)
    merged = merged[required].copy()
    merged.rename(columns={movie_id_column: "movie_id"}, inplace=True)
    merged.dropna(subset=["overview"], inplace=True)

    def parse_list(value):
        try:
            parsed = ast.literal_eval(value) if isinstance(value, str) else []
            return parsed if isinstance(parsed, list) else []
        except (ValueError, SyntaxError):
            return []

    def names(value):
        return [item["name"] for item in parse_list(value) if isinstance(item, dict) and item.get("name")]

    merged["genres"] = merged["genres"].apply(names)
    merged["keywords"] = merged["keywords"].apply(names)
    merged["cast"] = merged["cast"].apply(lambda value: names(value)[:3])
    merged["crew"] = merged["crew"].apply(
        lambda value: [item["name"] for item in parse_list(value)
                       if isinstance(item, dict) and item.get("job") == "Director" and item.get("name")]
    )
    merged["overview_words"] = merged["overview"].fillna("").apply(lambda value: value.split())
    for column in ["genres", "keywords", "cast", "crew"]:
        merged[column] = merged[column].apply(lambda items: [word.replace(" ", "") for word in items])
    merged["tags"] = merged["overview_words"] + merged["genres"] + merged["keywords"] + merged["cast"] + merged["crew"]
    merged["tags"] = merged["tags"].apply(lambda items: " ".join(items).lower())
    stemmer = PorterStemmer()
    merged["tags"] = merged["tags"].apply(lambda value: " ".join(stemmer.stem(word) for word in value.split()))

    output_columns = ["movie_id", "title", "tags", "genres", "overview"]
    for column in ["vote_average", "vote_count", "release_date"]:
        if column in merged.columns:
            output_columns.append(column)
    result = merged[output_columns].drop_duplicates(subset=["title"]).reset_index(drop=True)
    vectorizer = CountVectorizer(max_features=5000, stop_words="english")
    vectors = vectorizer.fit_transform(result["tags"])
    similarity = cosine_similarity(vectors, dense_output=False)
    return result, similarity, vectorizer, vectors


def recommend(title, movies_df, similarity):
    matching = movies_df.index[movies_df["title"] == title].tolist()
    if not matching:
        return []
    selected_index = matching[0]
    scores = similarity[selected_index].toarray().ravel()
    ranked = scores.argsort()[::-1]
    return [int(index) for index in ranked if index != selected_index][:5]


def select_home_movie(title):
    st.session_state["movie_selector"] = title
    st.session_state["show_recommendations"] = True




# -------------------- AI MOVIE RECOMMENDATION HELPERS --------------------
def recommend_from_ai_preferences(preferences, movies_df, vectorizer, vectors, similarity):
    """Rank actual movies from the local TMDB dataset using Gemini-extracted preferences."""
    reference = str(preferences.get("reference_movie") or "").strip()
    if reference:
        titles = movies_df["title"].astype(str)
        exact = movies_df.index[titles.str.casefold() == reference.casefold()].tolist()
        partial = movies_df.index[titles.str.contains(re.escape(reference), case=False, na=False)].tolist()
        matches = exact or partial
        if matches:
            selected_title = str(movies_df.iloc[matches[0]]["title"])
            matches = recommend(selected_title, movies_df, similarity)
            if matches:
                return matches, f"Movies similar to **{selected_title}**"

    terms = []
    for key in ("genres", "keywords", "actors", "directors", "mood", "themes"):
        value = preferences.get(key, [])
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list):
            terms.extend(str(x) for x in value if str(x).strip())

    stemmer = PorterStemmer()
    query = " ".join(
        stemmer.stem(word)
        for term in terms
        for word in re.findall(r"[A-Za-z0-9]+", term.lower())
    )
    if not query:
        return [], "Please mention a genre, mood, actor, director, or reference movie so I can find relevant films."

    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, vectors).ravel()
    if "vote_average" in movies_df.columns:
        ratings = pd.to_numeric(movies_df["vote_average"], errors="coerce").fillna(0).to_numpy()
        scores = scores + (ratings / 10.0) * 0.015

    ranked = scores.argsort()[::-1]
    return [int(i) for i in ranked if scores[i] > 0][:5], "Movies matched to your preferences"


def render_movie_recommendation_cards(indices, movies_df):
    """Render up to five dataset movies using existing TMDB poster and watch helpers."""
    if not indices:
        st.info("I couldn't find strong matches in this dataset. Try another description.")
        return

    columns = st.columns(5, gap="medium")
    for column, index in zip(columns, indices):
        movie = movies_df.iloc[index]
        with column:
            poster_url = movie_poster(movie["movie_id"])
            if poster_url:
                st.image(poster_url, use_container_width=True)
            else:
                st.markdown('<div class="poster-placeholder">🎬</div>', unsafe_allow_html=True)

            safe_title = html.escape(str(movie["title"]))
            st.markdown(
                f'<div class="movie-title-box"><div class="movie-title-text">{safe_title}</div></div>',
                unsafe_allow_html=True
            )
            rating = ""
            if "vote_average" in movies_df.columns and pd.notna(movie.get("vote_average")):
                rating = f"⭐ {float(movie['vote_average']):.1f} / 10"
            st.markdown(f'<div class="movie-rating">{rating}</div>', unsafe_allow_html=True)

            genres = movie.get("genres", [])
            genre_text = html.escape(" · ".join(genres[:2])) if isinstance(genres, list) and genres else "Genre unavailable"
            st.markdown(f'<div class="movie-genres">{genre_text}</div>', unsafe_allow_html=True)

            watch_url = fetch_watch_url(movie["movie_id"])
            st.markdown(
                f'<div class="movie-watch-link"><a href="{html.escape(watch_url, quote=True)}" target="_blank" rel="noopener noreferrer">▶ Where to watch ↗</a></div>',
                unsafe_allow_html=True
            )


# -------------------- FEATURED HERO --------------------
FEATURED_MOVIE_ID = 338953  # Fantastic Beasts: The Secrets of Dumbledore
featured = fetch_movie_details(FEATURED_MOVIE_ID)
featured_backdrop = featured.get("backdrop_url")
featured_watch_url = fetch_watch_url(FEATURED_MOVIE_ID)

# Keep dark overlays in front of the backdrop while allowing the image to show through.
if featured_backdrop:
    hero_background = (
        "linear-gradient(90deg, rgba(9,10,13,.94) 0%, rgba(9,10,13,.70) 42%, rgba(9,10,13,.12) 100%),"
        "linear-gradient(0deg, rgba(9,10,13,.55), rgba(9,10,13,.06)),"
        f"url('{featured_backdrop}')"
    )
else:
    hero_background = "linear-gradient(120deg,#29213b 0%,#17151f 60%,#101116 100%)"

st.markdown(
    f"""
    <section class="hero" style="background-image: {hero_background};">
      <div class="hero-content">
        <div class="eyebrow">✦ Featured movie</div>
        <h1>Find your next<br>favourite movie.</h1>
        <p>Browse films, select one you love, and discover five movies with similar content, genres, cast, and keywords.</p>
        <div class="hero-actions">
          <a class="hero-link" href="{html.escape(featured_watch_url, quote=True)}" target="_blank" rel="noopener noreferrer">▶ Watch options</a>
          <a class="hero-link secondary" href="https://www.themoviedb.org/movie/{FEATURED_MOVIE_ID}" target="_blank" rel="noopener noreferrer">Movie details ↗</a>
        </div>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

# -------------------- APP CONTENT --------------------
try:
    with st.spinner("Preparing your cinematic universe..."):
        movies, similarity, vectorizer, vectors = load_recommender()

    all_titles = sorted(movies["title"].dropna().astype(str).unique().tolist())
    if "movie_selector" not in st.session_state:
        st.session_state["movie_selector"] = None
    if "show_recommendations" not in st.session_state:
        st.session_state["show_recommendations"] = False

    st.markdown('<div class="section-heading">Popular Movies</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Choose any movie below to discover your top five similar matches.</div>', unsafe_allow_html=True)

    if "vote_count" in movies.columns:
        sort_columns = ["vote_count"] + (["vote_average"] if "vote_average" in movies.columns else [])
        home_movies = movies.sort_values(sort_columns, ascending=False).head(15)
    elif "vote_average" in movies.columns:
        home_movies = movies.sort_values("vote_average", ascending=False).head(15)
    else:
        home_movies = movies.head(15)

    home_rows = [home_movies.iloc[i:i + 5] for i in range(0, len(home_movies), 5)]
    for row in home_rows:
        columns = st.columns(5, gap="medium")
        for column, (_, movie) in zip(columns, row.iterrows()):
            with column:
                poster_url = movie_poster(movie["movie_id"])
                if poster_url:
                    st.image(poster_url, use_container_width=True)
                else:
                    st.markdown('<div class="poster-placeholder">🎬</div>', unsafe_allow_html=True)
                safe_title = html.escape(str(movie["title"]))
                st.markdown(f'<div class="home-title">{safe_title}</div>', unsafe_allow_html=True)
                if "vote_average" in movies.columns and pd.notna(movie.get("vote_average")):
                    st.caption(f"⭐ {float(movie['vote_average']):.1f} / 10")
                st.button(
                    "Find similar movies", key=f"choose_{int(movie['movie_id'])}",
                    on_click=select_home_movie, args=(str(movie["title"]),),
                    use_container_width=True,
                )

    st.markdown("---")
    st.markdown('<div class="section-heading">Find a movie</div>', unsafe_allow_html=True)
    left, right = st.columns([3, 1])
    with left:
        selected = st.selectbox(
            "Search by movie title", options=all_titles, index=None,
            key="movie_selector", placeholder="Start typing a movie name...",
            label_visibility="collapsed",
        )
    with right:
        find_button = st.button("✨ Recommend top 5", type="primary", use_container_width=True)
    if find_button:
        st.session_state["show_recommendations"] = True

    if st.session_state["show_recommendations"]:
        selected = st.session_state.get("movie_selector")
        if not selected:
            st.info("Choose a movie from the shelf or search above first.")
        else:
            indices = recommend(selected, movies, similarity)
            safe_selected = html.escape(str(selected))
            st.markdown(f'<div class="section-heading">Because you selected {safe_selected}</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-subtitle">Your five closest content-based matches.</div>', unsafe_allow_html=True)
            if not indices:
                st.info("No recommendations found for this movie.")
            else:
                recommendation_columns = st.columns(5, gap="medium")
                for column, index in zip(recommendation_columns, indices):
                    movie = movies.iloc[index]
                    with column:
                        poster_url = movie_poster(movie["movie_id"])
                        if poster_url:
                            st.image(poster_url, use_container_width=True)
                        else:
                            st.markdown('<div class="poster-placeholder">🎬</div>', unsafe_allow_html=True)
                        safe_title = html.escape(str(movie["title"]))
                        st.markdown(f'<div class="movie-title-box"><div class="movie-title-text">{safe_title}</div></div>', unsafe_allow_html=True)
                        rating_html = ""
                        if "vote_average" in movies.columns and pd.notna(movie.get("vote_average")):
                            rating_html = f"⭐ {float(movie['vote_average']):.1f} / 10"
                        st.markdown(f'<div class="movie-rating">{rating_html}</div>', unsafe_allow_html=True)
                        genres = movie.get("genres", [])
                        genre_text = html.escape(" · ".join(genres[:2])) if isinstance(genres, list) and genres else "Genre unavailable"
                        st.markdown(f'<div class="movie-genres">{genre_text}</div>', unsafe_allow_html=True)
                        watch_url = fetch_watch_url(movie["movie_id"])
                        st.markdown(
                            f'<div class="movie-watch-link"><a href="{html.escape(watch_url, quote=True)}" target="_blank" rel="noopener noreferrer">▶ Where to watch ↗</a></div>',
                            unsafe_allow_html=True,
                        )


    # -------------------- AI MOVIE ASSISTANT --------------------
    st.markdown("---")
    st.markdown('<div class="section-heading">🤖 AI Movie Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Describe the kind of movie you want. Gemini understands your preferences; CineMatch finds real matches in its dataset.</div>',
        unsafe_allow_html=True
    )

    if "ai_chat_messages" not in st.session_state:
        st.session_state["ai_chat_messages"] = []
    if "ai_last_recommendations" not in st.session_state:
        st.session_state["ai_last_recommendations"] = []

    for message in st.session_state["ai_chat_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_prompt = st.chat_input("e.g. Suggest mind-bending sci-fi movies like Interstellar...")
    if user_prompt:
        st.session_state["ai_chat_messages"].append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Understanding your movie preferences..."):
                try:
                    history = st.session_state["ai_chat_messages"][-8:-1]
                    preferences = extract_movie_preferences(user_prompt, history)
                    indices, explanation = recommend_from_ai_preferences(
                        preferences, movies, vectorizer, vectors, similarity
                    )
                    assistant_text = (
                        f"{explanation}\n\n"
                        "These matches come from CineMatch's movie dataset. "
                        "You can refine your request with another preference."
                    )
                    st.markdown(assistant_text)
                    st.session_state["ai_last_recommendations"] = indices
                    st.session_state["ai_chat_messages"].append(
                        {"role": "assistant", "content": assistant_text}
                    )
                
                except Exception as error:
                    assistant_text = "I couldn't process that request. Please try again."
                
                    st.error(assistant_text)
                
                    # Show the actual error for debugging
                    st.error(f"Error type: {type(error).__name__}")
                    st.exception(error)
                
                    st.session_state["ai_chat_messages"].append(
                        {"role": "assistant", "content": assistant_text}
                    )
                
                
                    if st.session_state["ai_last_recommendations"]:
                        st.markdown("#### Your AI-powered movie matches")
                        render_movie_recommendation_cards(st.session_state["ai_last_recommendations"], movies)
                
                    if st.button("Clear AI chat", key="clear_ai_chat"):
                        st.session_state["ai_chat_messages"] = []
                        st.session_state["ai_last_recommendations"] = []
                        st.rerun()
                
                    st.caption("Recommendations are algorithmic matches, not a guarantee of personal preference. Watch links show legal availability where listed; playback may require a subscription.")
                    st.caption("Movie data and artwork provided by TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.")

except FileNotFoundError:
    st.error("Dataset not found. Keep both TMDB CSV files in the same folder as app.py.")
except Exception as error:
    st.error(f"Something went wrong: {error}")
    st.exception(error)
