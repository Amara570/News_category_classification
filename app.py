from __future__ import annotations

import html

import streamlit as st

from predictor import NewsClassifier, PredictionError


st.set_page_config(
    page_title="NewsLens | News category classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading your trained classifier…")
def load_classifier() -> NewsClassifier:
    return NewsClassifier()


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #172f35;
        --muted: #718187;
        --teal: #0e8f83;
        --teal-dark: #08756d;
        --teal-soft: #e8f6f3;
        --line: #e8eeed;
        --surface: #ffffff;
        --canvas: #f6f9f8;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 87% 2%, rgba(201, 239, 230, .45), transparent 25rem),
            var(--canvas);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1180px;
        padding: 2rem 2rem 3.5rem;
    }
    h1, h2, h3, p, label { font-family: 'DM Sans', sans-serif; }
    .brand {
        display: flex; align-items: center; gap: .75rem;
        color: var(--ink); font-weight: 800; letter-spacing: -.04em;
        font-family: 'Manrope', sans-serif; font-size: 1.16rem;
    }
    .brand-mark {
        width: 42px; height: 42px; display: grid; place-items: center;
        border-radius: 14px; background: var(--teal); color: white; font-size: 1.2rem;
        box-shadow: 0 8px 18px rgba(14, 143, 131, .2);
    }
    .topline {
        display: flex; align-items: center; justify-content: space-between;
        margin: .25rem 0 3.2rem;
    }
    .status-pill {
        color: #38796f; background: #e7f5f1; border: 1px solid #d5ece6;
        border-radius: 99px; padding: .5rem .85rem; font-size: .79rem; font-weight: 600;
    }
    .hero { margin: 0 auto 2.2rem; max-width: 760px; text-align: center; }
    .eyebrow {
        color: var(--teal-dark); text-transform: uppercase; letter-spacing: .14em;
        font-size: .73rem; font-weight: 700; margin-bottom: .85rem;
    }
    .hero h1 {
        color: var(--ink); font-family: 'Manrope', sans-serif;
        letter-spacing: -.055em; font-size: clamp(2.35rem, 5vw, 3.8rem);
        line-height: 1.1; font-weight: 800; margin: 0;
    }
    .hero h1 span { color: var(--teal); }
    .hero p {
        max-width: 570px; color: var(--muted); line-height: 1.7;
        font-size: 1.02rem; margin: 1rem auto 0;
    }
    .section-label {
        color: #334b50; font-size: .9rem; font-weight: 700; margin: 0 0 .65rem;
    }
    .hint { color: var(--muted); font-size: .83rem; margin: 0 0 .8rem; }
    [data-testid="stTextArea"] textarea {
        background: var(--surface); color: var(--ink); border: 1px solid #dfe9e7;
        border-radius: 16px; padding: 1rem 1.05rem; line-height: 1.6;
        box-shadow: 0 5px 18px rgba(34, 65, 63, .035);
    }
    [data-testid="stTextArea"] textarea:focus {
        border-color: #54b7a9; box-shadow: 0 0 0 3px rgba(14, 143, 131, .12);
    }
    [data-testid="stTextArea"] label { display: none; }
    div.stButton > button {
        border: 0; border-radius: 12px; min-height: 3.1rem; padding: .7rem 1.4rem;
        background: var(--teal); color: white; font-weight: 700;
        box-shadow: 0 8px 17px rgba(14, 143, 131, .18);
        transition: transform .15s ease, background .15s ease, box-shadow .15s ease;
    }
    div.stButton > button:hover {
        background: var(--teal-dark); color: white; transform: translateY(-1px);
        box-shadow: 0 11px 20px rgba(14, 143, 131, .23);
    }
    div.stButton > button:disabled {
        background: #b7d9d3; color: white; box-shadow: none;
    }
    .result-card {
        margin-top: 1.5rem; border: 1px solid #dcece8; border-radius: 20px;
        background: linear-gradient(135deg, #fff 20%, #f0faf7 100%);
        padding: 1.5rem 1.65rem; box-shadow: 0 14px 34px rgba(30, 78, 70, .07);
    }
    .result-top {
        display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;
    }
    .result-label { color: var(--muted); font-size: .78rem; font-weight: 600; }
    .result-category {
        display: flex; align-items: center; gap: .8rem; margin-top: .5rem;
        color: var(--ink); font: 800 1.8rem 'Manrope', sans-serif; letter-spacing: -.04em;
    }
    .result-icon {
        display: grid; place-items: center; width: 48px; height: 48px;
        background: var(--teal-soft); border-radius: 15px; font-size: 1.45rem;
    }
    .confidence {
        color: var(--teal-dark); background: #e4f4ef; border-radius: 99px;
        padding: .48rem .7rem; font-size: .82rem; font-weight: 700; white-space: nowrap;
    }
    .bar-track {
        height: 9px; overflow: hidden; margin-top: 1.35rem;
        background: #dcece8; border-radius: 99px;
    }
    .bar-fill {
        height: 100%; border-radius: inherit;
        background: linear-gradient(90deg, #55c5ae, #078c7d);
    }
    .bar-caption {
        display: flex; justify-content: space-between; color: var(--muted);
        font-size: .75rem; margin-top: .5rem;
    }
    .category-row {
        display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem;
        margin-top: 2.5rem;
    }
    .category-chip {
        display: flex; align-items: center; gap: .65rem; padding: .85rem .95rem;
        background: rgba(255,255,255,.82); border: 1px solid var(--line);
        border-radius: 14px; color: #52676b; font-size: .82rem; font-weight: 600;
        box-shadow: 0 5px 14px rgba(34, 65, 63, .025);
    }
    .category-chip span { font-size: 1rem; }
    .footer-note {
        margin-top: 2rem; color: #93a2a3; text-align: center; font-size: .75rem;
    }
    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] { padding: 1.25rem 1rem 2.5rem; }
        .topline { margin-bottom: 2.4rem; }
        .status-pill { font-size: .7rem; }
        .category-row { grid-template-columns: repeat(2, 1fr); }
        .result-card { padding: 1.2rem; }
        .result-category { font-size: 1.45rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topline">
        <div class="brand"><div class="brand-mark">N</div>NewsLens</div>
        <div class="status-pill">● &nbsp; AI-powered classification</div>
    </div>
    <div class="hero">
        <div class="eyebrow">Understand the story at a glance</div>
        <h1>Every headline has<br>a <span>category.</span></h1>
        <p>Drop in a headline or article and let your trained AI model find the story behind it.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-label">Your news text</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hint">Paste a headline or a longer article below. The more context, the better.</div>',
    unsafe_allow_html=True,
)
news_text = st.text_area(
    "News text",
    placeholder="For example: Global markets rally as technology shares lead a broad recovery...",
    height=190,
    max_chars=20000,
    label_visibility="collapsed",
)

button_col, _ = st.columns([1, 2.1])
with button_col:
    predict_clicked = st.button(
        "✦  Predict category",
        type="primary",
        use_container_width=True,
        disabled=not news_text.strip(),
    )

if predict_clicked:
    try:
        classifier = load_classifier()
        prediction = classifier.predict(news_text)
    except PredictionError as error:
        st.error(str(error))
    else:
        category = html.escape(prediction.category)
        icon = prediction.icon
        confidence = prediction.confidence
        percentage = confidence * 100
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-top">
                    <div>
                        <div class="result-label">PREDICTED CATEGORY</div>
                        <div class="result-category"><span class="result-icon">{icon}</span>{category}</div>
                    </div>
                    <div class="confidence">{percentage:.1f}% confidence</div>
                </div>
                <div class="bar-track"><div class="bar-fill" style="width:{percentage:.2f}%"></div></div>
                <div class="bar-caption"><span>Model confidence</span><span>{percentage:.1f}%</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="category-row">
        <div class="category-chip"><span>🌍</span> World</div>
        <div class="category-chip"><span>⚽</span> Sports</div>
        <div class="category-chip"><span>📈</span> Business</div>
        <div class="category-chip"><span>💡</span> Sci/Tech</div>
    </div>
    <div class="footer-note">Powered by your saved LSTM + Attention model · Your text stays on this app</div>
    """,
    unsafe_allow_html=True,
)
