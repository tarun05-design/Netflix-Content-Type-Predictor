import pickle
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Netflix Content Predictor",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "random_forest_model.pkl"
DATA_PATH = BASE_DIR / "cleaned_netflix_titles.csv"
FEATURES = ["release_year", "genre_count", "title_word_count"]

# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    .block-container { padding-top: 2rem; }

    .hero {
        background: linear-gradient(135deg, #141414 0%, #2b0a0a 60%, #E50914 140%);
        border-radius: 18px;
        padding: 2.2rem 2.5rem;
        margin-bottom: 1.8rem;
        box-shadow: 0 8px 30px rgba(229, 9, 20, 0.25);
    }
    .hero h1 {
        color: #ffffff;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        color: #d9d9d9;
        font-size: 1.05rem;
        margin-top: 0.5rem;
        margin-bottom: 0;
    }

    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&display=swap');
    .netflix-wordmark {
        font-family: 'Bebas Neue', 'Inter', sans-serif;
        color: #E50914;
        font-weight: 700;
        letter-spacing: 1px;
        text-shadow: 1px 1px 0 #8a0509;
    }
    .netflix-wordmark.lg { font-size: 2.6rem; line-height: 1; }
    .netflix-wordmark.sm { font-size: 1.6rem; line-height: 1; }

    .section-card {
        background: #16181d;
        border: 1px solid #2a2d34;
        border-radius: 14px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #16181d;
        border: 1px solid #2a2d34 !important;
        border-radius: 14px !important;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #f5f5f5;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .result-card {
        padding: 1.8rem;
        border-radius: 16px;
        text-align: center;
        margin-top: 0.5rem;
        animation: fadeIn 0.4s ease-in;
    }
    .movie-card { background: linear-gradient(135deg, #E50914 0%, #6e0a0a 100%); }
    .tv-card { background: linear-gradient(135deg, #2b2b2b 0%, #545454 100%); }
    .result-card h1 { color: white; margin: 0; font-size: 2.3rem; font-weight: 800; }
    .result-card p { color: #f0f0f0; margin: 0.4rem 0 0 0; font-size: 1rem; }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    div.stButton > button {
        background: linear-gradient(135deg, #E50914 0%, #b80710 100%);
        color: white;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.65rem 1.4rem;
        width: 100%;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(229, 9, 20, 0.35);
        color: white;
    }

    [data-testid="stMetric"] {
        background: #16181d;
        border: 1px solid #2a2d34;
        border-radius: 12px;
        padding: 0.8rem;
    }

    .footer-note {
        text-align: center;
        color: #777;
        font-size: 0.85rem;
        margin-top: 2rem;
    }

    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-red { background: rgba(229,9,20,0.15); color: #ff4b55; border: 1px solid rgba(229,9,20,0.4); }
    .badge-grey { background: rgba(150,150,150,0.15); color: #cfcfcf; border: 1px solid rgba(150,150,150,0.3); }

    .info-tile {
        background: #1b1e24;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        border-left: 3px solid #E50914;
        margin-bottom: 0.6rem;
    }
    .info-tile b { color: #fff; }

    [data-testid="stSidebar"] {
        background: #0b0c0f;
        border-right: 1px solid #23252b;
    }

    [data-baseweb="tab-list"] {
        gap: 4px;
    }
    [data-baseweb="tab"] {
        background-color: #16181d;
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1rem;
    }

    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #0e1014; }
    ::-webkit-scrollbar-thumb { background: #3a3d44; border-radius: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Robust loaders with friendly errors
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


model = load_model()
df = load_data()

missing = []
if model is None:
    missing.append(f"`{MODEL_PATH.name}`")
if df is None:
    missing.append(f"`{DATA_PATH.name}`")

if missing:
    st.markdown(
        '<div class="hero"><span class="netflix-wordmark lg">NETFLIX</span>'
        '<h1 style="margin-top:0.4rem;">🎬 Content Type Predictor</h1>'
        '<p>Movie vs TV Show prediction, powered by a Random Forest model.</p></div>',
        unsafe_allow_html=True,
    )
    st.error(
        f"Missing required file(s): {', '.join(missing)}.\n\n"
        f"Place them in the **same folder** as `app.py`:\n\n"
        f"```\n{BASE_DIR}\n├── app.py\n├── random_forest_model.pkl\n├── cleaned_netflix_titles.csv\n```"
    )
    st.stop()

# Validate dataset has the expected columns
required_cols = {"title", "type", "release_year", "genre_count", "title_word_count", "listed_in"}
missing_cols = required_cols - set(df.columns)
if missing_cols:
    st.error(f"The dataset is missing expected column(s): {', '.join(sorted(missing_cols))}")
    st.stop()

# ----------------------------------------------------------------------
# Hero header
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <span class="netflix-wordmark lg">NETFLIX</span>
        <h1 style="margin-top:0.4rem;">🎬 Content Type Predictor</h1>
        <p>Predict whether a title is a <b>Movie</b> or a <b>TV Show</b> using a
        Random Forest model trained on Netflix's catalog.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="text-align:center; padding: 0.5rem 0 1rem 0;">'
        '<span class="netflix-wordmark sm">NETFLIX</span><br>'
        '<span style="font-size:0.85rem; color:#999;">Content Type Predictor</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("##### 🧭 Navigation")
    page = st.radio("", ["🔮 Predict", "📊 Dataset Explorer", "ℹ️ About"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("##### 📦 System status")
    st.markdown(
        f'<div class="info-tile">✅ <b>Dataset</b> — {len(df):,} titles loaded</div>'
        f'<div class="info-tile">✅ <b>Model</b> — {type(model).__name__}</div>'
        f'<div class="info-tile">🌳 <b>Trees</b> — {getattr(model, "n_estimators", "N/A")}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        '<span class="badge badge-red">Movie</span><span class="badge badge-grey">TV Show</span>',
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------
# PREDICT PAGE
# ----------------------------------------------------------------------
if page == "🔮 Predict":
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        box1 = st.container(border=True)
        with box1:
            st.markdown('<div class="section-title">🎚️ Manual input</div>', unsafe_allow_html=True)

            min_year = int(df["release_year"].min())
            max_year = max(int(df["release_year"].max()), 2026)
            release_year = st.slider("Release year", min_value=min_year, max_value=max_year, value=2020, step=1)

            max_genre = max(int(df["genre_count"].max()), 1)
            genre_count = st.slider("Number of genres listed", min_value=1, max_value=max_genre, value=2, step=1)

            max_words = max(int(df["title_word_count"].max()), 1)
            title_word_count = st.slider("Number of words in title", min_value=1, max_value=max_words, value=3, step=1)

            predict_clicked = st.button("🚀 Predict Content Type", use_container_width=True)

    with col2:
        box2 = st.container(border=True)
        with box2:
            st.markdown('<div class="section-title">🔎 Or pick an existing title</div>', unsafe_allow_html=True)

            title_options = ["-- none --"] + sorted(df["title"].dropna().unique().tolist())
            title_choice = st.selectbox("Search a title from the dataset", options=title_options)

            used_existing = title_choice != "-- none --"
            if used_existing:
                row = df[df["title"] == title_choice].iloc[0]
                st.info(
                    f"**{row['title']}**  \n"
                    f"Release year: {int(row['release_year'])}  \n"
                    f"Genres: {row['listed_in']}  \n"
                    f"Actual type: **{row['type']}**"
                )
                release_year = int(row["release_year"])
                genre_count = int(row["genre_count"])
                title_word_count = int(row["title_word_count"])
            else:
                st.caption("Pick a title here to auto-fill its real feature values, or use the manual sliders.")

    if predict_clicked or used_existing:
        try:
            X = pd.DataFrame([[release_year, genre_count, title_word_count]], columns=FEATURES)
            prediction = model.predict(X)[0]
            proba = model.predict_proba(X)[0]
            prob_dict = dict(zip(model.classes_, proba))

            card_class = "movie-card" if prediction == "Movie" else "tv-card"
            icon = "🎥" if prediction == "Movie" else "📺"
            confidence = prob_dict[prediction] * 100
            accent = "#E50914" if prediction == "Movie" else "#9c9c9c"

            st.markdown("---")
            resA, resB = st.columns([1, 1], gap="large")

            with resA:
                st.markdown(
                    f"""
                    <div class="result-card {card_class}">
                        <h1>{icon} {prediction}</h1>
                        <p>Confidence: {confidence:.1f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("###### Inputs used")
                st.markdown(
                    f'<div class="info-tile">📅 <b>Release year:</b> {release_year}</div>'
                    f'<div class="info-tile">🏷️ <b>Genre count:</b> {genre_count}</div>'
                    f'<div class="info-tile">🔤 <b>Title word count:</b> {title_word_count}</div>',
                    unsafe_allow_html=True,
                )

            with resB:
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=confidence,
                        number={"suffix": "%", "font": {"color": "#fff", "size": 40}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#777"},
                            "bar": {"color": accent},
                            "bgcolor": "#1b1e24",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 50], "color": "#23252b"},
                                {"range": [50, 80], "color": "#2c2f37"},
                            ],
                        },
                        title={"text": "Model confidence", "font": {"color": "#cfcfcf", "size": 16}},
                    )
                )
                gauge.update_layout(
                    height=260, margin=dict(t=40, b=10, l=20, r=20),
                    paper_bgcolor="rgba(0,0,0,0)", font_color="#e6e6e6",
                )
                st.plotly_chart(gauge, use_container_width=True)

                prob_df = pd.DataFrame({"Type": list(prob_dict.keys()), "Probability": list(prob_dict.values())})
                fig = px.bar(
                    prob_df, x="Probability", y="Type", color="Type", orientation="h",
                    color_discrete_map={"Movie": "#E50914", "TV Show": "#8a8a8a"},
                    text=prob_df["Probability"].apply(lambda v: f"{v*100:.1f}%"),
                    range_x=[0, 1],
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(
                    showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#e6e6e6", margin=dict(t=10, b=10, l=10, r=30), height=160,
                    yaxis_title="", xaxis_title="",
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ----------------------------------------------------------------------
# DATASET EXPLORER PAGE
# ----------------------------------------------------------------------
elif page == "📊 Dataset Explorer":
    st.markdown('<div class="section-title">📈 Overview</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎞️ Total titles", f"{len(df):,}")
    c2.metric("🎥 Movies", f"{(df['type']=='Movie').sum():,}")
    c3.metric("📺 TV Shows", f"{(df['type']=='TV Show').sum():,}")
    c4.metric("📅 Year range", f"{int(df['release_year'].min())}–{int(df['release_year'].max())}")

    st.write("")
    colA, colB = st.columns(2)
    with colA:
        boxA = st.container(border=True)
        with boxA:
            fig1 = px.histogram(
                df, x="type", color="type",
                color_discrete_map={"Movie": "#E50914", "TV Show": "#8a8a8a"},
                title="Movies vs TV Shows",
            )
            fig1.update_layout(
                showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e6e6e6",
            )
            st.plotly_chart(fig1, use_container_width=True)

    with colB:
        boxB = st.container(border=True)
        with boxB:
            year_df = df.groupby(["release_year", "type"]).size().reset_index(name="count")
            fig2 = px.line(
                year_df, x="release_year", y="count", color="type",
                color_discrete_map={"Movie": "#E50914", "TV Show": "#8a8a8a"},
                title="Titles by release year",
            )
            fig2.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#e6e6e6",
            )
            st.plotly_chart(fig2, use_container_width=True)

    boxC = st.container(border=True)
    with boxC:
        st.markdown('<div class="section-title">🏷️ Top genres</div>', unsafe_allow_html=True)
        genre_series = df["listed_in"].dropna().str.split(",").explode().str.strip()
        top_genres = genre_series.value_counts().head(12).reset_index()
        top_genres.columns = ["genre", "count"]
        fig3 = px.bar(
            top_genres.sort_values("count"), x="count", y="genre", orientation="h",
            color="count", color_continuous_scale=["#3a1313", "#E50914"],
        )
        fig3.update_layout(
            showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font_color="#e6e6e6", coloraxis_showscale=False, yaxis_title="", xaxis_title="Number of titles",
            margin=dict(t=10),
        )
        st.plotly_chart(fig3, use_container_width=True)

    boxD = st.container(border=True)
    with boxD:
        st.markdown('<div class="section-title">🗂️ Browse raw data</div>', unsafe_allow_html=True)
        type_filter = st.multiselect(
            "Filter by type", options=df["type"].unique().tolist(), default=df["type"].unique().tolist()
        )
        filtered = df[df["type"].isin(type_filter)] if type_filter else df
        st.dataframe(filtered, use_container_width=True, height=400)
        st.caption(f"Showing {len(filtered):,} of {len(df):,} titles")

# ----------------------------------------------------------------------
# ABOUT PAGE
# ----------------------------------------------------------------------
else:
    aboutA, aboutB = st.columns([1.3, 1], gap="large")

    with aboutA:
        boxA = st.container(border=True)
        with boxA:
            st.markdown('<div class="section-title">ℹ️ About this app</div>', unsafe_allow_html=True)
            st.markdown(
                """
                This app predicts whether a Netflix title is a **Movie** or a **TV Show**
                using a `RandomForestClassifier` trained on three features:
                """
            )
            st.markdown(
                '<div class="info-tile">📅 <b>release_year</b> — the year the title was released</div>'
                '<div class="info-tile">🏷️ <b>genre_count</b> — number of genres listed for the title</div>'
                '<div class="info-tile">🔤 <b>title_word_count</b> — number of words in the title</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                The model and dataset were produced in the accompanying notebook
                (`netflix1.ipynb`), trained on the Kaggle Netflix Titles dataset.
                """
            )
            st.markdown(
                '<span class="badge badge-red">Streamlit</span>'
                '<span class="badge badge-grey">scikit-learn</span>'
                '<span class="badge badge-grey">Plotly</span>'
                '<span class="badge badge-grey">Pandas</span>',
                unsafe_allow_html=True,
            )

    with aboutB:
        boxB = st.container(border=True)
        with boxB:
            st.markdown('<div class="section-title">⚙️ Model details</div>', unsafe_allow_html=True)
            st.code(
                f"Model type:   {type(model).__name__}\n"
                f"Features:     {FEATURES}\n"
                f"Classes:      {list(model.classes_)}\n"
                f"n_estimators: {getattr(model, 'n_estimators', 'N/A')}",
                language="text",
            )

        boxC = st.container(border=True)
        with boxC:
            st.markdown('<div class="section-title">📁 Required files</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="info-tile">🐍 <b>app.py</b></div>'
                '<div class="info-tile">🌲 <b>random_forest_model.pkl</b></div>'
                '<div class="info-tile">📄 <b>cleaned_netflix_titles.csv</b></div>',
                unsafe_allow_html=True,
            )

st.markdown('<p class="footer-note">Built with Streamlit · Netflix Type Prediction Project</p>', unsafe_allow_html=True)