import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
from pydantic import BaseModel, Field

from surprise import Dataset, Reader, KNNBasic
from google import genai

# ── Config ─────────────────────────────────────────────────────────────────
TOP_N_CF            = 10
TOP_N_LLM           = 5
RANDOM_STATE        = 6604
GEMINI_MODEL        = "gemini-2.5-flash-lite"

# ── Pydantic schema for structured LLM output ──────────────────────────────
class Pick(BaseModel):
    rank       : int   = Field(description="Re-ranked position, starting at 1.")
    title      : str   = Field(description="Exact book title from the candidate list.")
    author     : str   = Field(description="Author(s) exactly as given in the candidate list.")
    explanation: str   = Field(description="1-2 sentences explaining why this book fits the user preference.")

# ── Cached data & model ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    books   = pd.read_csv("Books.csv")
    ratings = pd.read_csv("Ratings.csv")

    ratings = ratings.dropna(subset=["book_id", "user_id", "rating"])
    ratings["rating"] = ratings["rating"].astype(int)
    ratings = ratings[ratings["rating"].between(1, 5)]
    ratings = ratings.drop_duplicates(subset=["user_id", "book_id"], keep="last")
    ratings = ratings[ratings["book_id"].isin(books["book_id"])]

    books["original_publication_year"] = pd.to_numeric(
        books["original_publication_year"], errors="coerce"
    )
    return books, ratings

@st.cache_resource
def fit_user_knn():
    books, ratings = load_data()
    reader   = Reader(rating_scale=(1, 5))
    data     = Dataset.load_from_df(ratings[["user_id", "book_id", "rating"]], reader)
    trainset = data.build_full_trainset()

    model = KNNBasic(
        k=40,
        sim_options={"name": "cosine", "user_based": True},
        verbose=False
    )
    model.fit(trainset)
    return model

def get_top_n_cf(user_id, model, ratings_df, books_df, n=TOP_N_CF):
    rated_books = set(ratings_df.loc[ratings_df["user_id"] == user_id, "book_id"])
    unseen      = set(ratings_df["book_id"].unique()) - rated_books

    predictions = [(bid, model.predict(user_id, bid).est) for bid in unseen]
    predictions.sort(key=lambda x: x[1], reverse=True)

    top_df = pd.DataFrame(predictions[:n], columns=["book_id", "predicted_rating"])
    top_df = top_df.merge(
        books_df[["book_id", "title", "authors", "original_publication_year",
                  "average_rating", "ratings_count"]],
        on="book_id", how="left"
    )
    top_df["rank"] = range(1, len(top_df) + 1)
    return top_df[["rank", "book_id", "title", "authors",
                   "original_publication_year", "average_rating",
                   "ratings_count", "predicted_rating"]]

def build_system_instruction():
    return (
        "You are a book recommendation assistant for Goodreads. "
        "You will receive candidate books produced by a collaborative-filtering model "
        "and a user's stated reading preference. "
        "Re-rank ONLY the candidate books provided — do not suggest any new books. "
        "Return the top books that best match the user preference, with a short personalized explanation."
    )

def build_prompt(user_preference, candidates, top_n_llm):
    book_list = ""
    for _, row in candidates.iterrows():
        year = int(row["original_publication_year"]) if pd.notna(row["original_publication_year"]) else "Unknown"
        book_list += (
            f"- CF Rank {int(row['rank'])}: \"{row['title']}\" by {row['authors']} "
            f"({year}), avg rating {row['average_rating']:.2f}, "
            f"predicted rating {row['predicted_rating']:.2f}\n"
        )
    return (
        f"User preference: {user_preference}\n\n"
        f"Return the top {top_n_llm} re-ranked picks.\n\n"
        f"Candidate books:\n{book_list}"
    )

def llm_rerank(client, user_preference, candidates, top_n_llm=TOP_N_LLM):
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=build_prompt(user_preference, candidates, top_n_llm),
        config={
            "system_instruction" : build_system_instruction(),
            "response_mime_type" : "application/json",
            "response_schema"    : list[Pick],
            "temperature"        : 0.4,
            "max_output_tokens"  : 1024,
        },
    )
    return response.parsed

# ── App ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Goodreads Book Recommender", page_icon="📚", layout="wide")

with st.spinner("Loading data and training collaborative filtering model…"):
    books, ratings = load_data()
    cf_model = fit_user_knn()

with st.sidebar:
    st.header("⚙️ Settings")

    user_ids = sorted(ratings["user_id"].unique())
    min_id, max_id = int(user_ids[0]), int(user_ids[-1])
    user_input = st.text_input(
        "User ID",
        value=str(user_ids[0]),
        help=f"Enter a user ID ({min_id}–{max_id})"
    )
    st.caption(f"{len(user_ids):,} users in dataset")

    st.divider()
    st.subheader("🔑 Gemini API Key")
    st.caption("Required for LLM re-ranking. Never stored or logged.")
    gemini_key = st.text_input("Paste your key here", type="password")

    st.subheader("💬 Reading Preference")
    user_pref = st.text_area(
        "What are you in the mood for?",
        placeholder="e.g. epic fantasy with rich world-building, or psychological thrillers with unreliable narrators",
        height=100
    )
    rerank_btn = st.button("✨ Re-rank with Gemini", disabled=not gemini_key)

st.title("📚 Goodreads Book Recommender")
st.caption("Collaborative Filtering (User-Based KNN) · Gemini LLM Re-Ranking · Team Hoya 1")

if not user_input.strip().isdigit():
    st.warning(f"Please enter a numeric user ID ({min_id}–{max_id}).")
    st.stop()

user_id = int(user_input)
if user_id not in set(user_ids):
    st.warning(f"User {user_id} not found. Enter an ID between {min_id} and {max_id}.")
    st.stop()

# ── Step 1: CF Recommendations ────────────────────────────────────────────
st.subheader(f"📖 Step 1 – User-Based KNN Top-{TOP_N_CF} for User {user_id}")
st.caption("Books ranked by predicted rating from the User-Based KNN collaborative filtering model.")

with st.spinner("Generating CF recommendations…"):
    cf_recs = get_top_n_cf(user_id, cf_model, ratings, books, n=TOP_N_CF)

display_df = cf_recs[["rank", "title", "authors", "original_publication_year",
                      "average_rating", "predicted_rating"]].copy()
display_df.columns = ["Rank", "Title", "Author(s)", "Year", "Avg Rating", "Predicted"]
display_df["Year"] = display_df["Year"].apply(lambda x: str(int(x)) if pd.notna(x) else "—")
display_df["Predicted"] = display_df["Predicted"].round(2)
display_df["Avg Rating"] = display_df["Avg Rating"].round(2)
st.dataframe(display_df.set_index("Rank"), use_container_width=True)

with st.expander(f"📋 Books user {user_id} has already rated"):
    history = (
        ratings[ratings["user_id"] == user_id]
        .merge(books[["book_id", "title", "authors"]], on="book_id")
        [["title", "authors", "rating"]]
        .sort_values("rating", ascending=False)
        .reset_index(drop=True)
    )
    history.index = history.index + 1
    history.columns = ["Title", "Author(s)", "Their Rating"]
    st.dataframe(history, use_container_width=True)

st.divider()

# ── Step 2: LLM Re-Ranking ────────────────────────────────────────────────
st.subheader(f"✨ Step 2 – Gemini Re-Ranking (Top-{TOP_N_LLM})")
st.caption("Gemini re-ranks the CF candidates based on your stated preference. No new books are added.")

if not gemini_key:
    st.info("Paste your Gemini API key in the sidebar to enable re-ranking.")
elif not user_pref.strip():
    st.info("Describe what you are in the mood for, then click **Re-rank with Gemini**.")
elif rerank_btn:
    try:
        client = genai.Client(api_key=gemini_key)
        with st.spinner("Asking Gemini to re-rank…"):
            reranked = llm_rerank(client, user_pref, cf_recs)
        st.success(f"Re-ranked for: *\"{user_pref}\"*")
        st.session_state["last_reranked"] = [(p.rank, p.title, p.author, p.explanation) for p in reranked]
        for pick in reranked:
            st.markdown(f"**{pick.rank}. {pick.title}** — *{pick.author}*")
            st.markdown(f"> {pick.explanation}")
            st.write("")
    except Exception as e:
        st.error(f"Gemini error: {e}")
        st.caption("Check your API key or try again if you hit a free-tier rate limit.")
elif "last_reranked" in st.session_state:
    st.info("Showing previous re-ranking. Click the button to refresh.")
    for rank, title, author, explanation in st.session_state["last_reranked"]:
        st.markdown(f"**{rank}. {title}** — *{author}*")
        st.markdown(f"> {explanation}")
        st.write("")