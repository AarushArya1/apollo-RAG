"""Streamlit front end for the Apollo 13 pipeline. Run with: streamlit run app.py"""

import os
import random

import streamlit as st

st.set_page_config(page_title="Ask Apollo 13", page_icon="🌒", layout="centered")


def star_field(count, seed):
    """A fixed set of stars, written as one CSS box-shadow list."""
    rng = random.Random(seed)
    return ", ".join(
        f"{rng.uniform(0, 100):.1f}vw {rng.uniform(0, 100):.1f}vh "
        f"rgba(235, 238, 245, {rng.uniform(0.2, 0.85):.2f})"
        for _ in range(count)
    )


STYLE = """
<style>
.stApp { background: #07090d; color: #e9e6df; }
header[data-testid="stHeader"], footer { display: none; }

/* sky: small and slightly larger stars */
.stars, .stars-large, .moon { z-index: -1; }
.stars, .stars-large { position: fixed; top: 0; left: 0; border-radius: 50%; pointer-events: none; }
.stars { width: 1px; height: 1px; box-shadow: STARS_SMALL; }
.stars-large { width: 2px; height: 2px; box-shadow: STARS_LARGE; }

/* the Moon's horizon along the bottom of the window */
.moon {
    position: fixed; left: 50%; top: 80vh; width: 170vw; height: 170vw;
    transform: translateX(-50%); border-radius: 50%; pointer-events: none;
    background: radial-gradient(circle at 50% 0%, #77756f 0%, #3b3b3b 14%, #16171a 34%, #07090d 55%);
    box-shadow: 0 -1px 2px rgba(255, 250, 235, 0.5), 0 -12px 70px rgba(200, 210, 230, 0.13);
}

.block-container { position: relative; z-index: 1; max-width: 680px; padding: TOP_SPACE 1.25rem 30vh; }

.title {
    font-family: Futura, "Century Gothic", "Avenir Next", sans-serif;
    font-size: clamp(2.2rem, 7vw, 3.5rem); font-weight: 500; line-height: 1.1;
    text-align: center; color: #f4f1ea;
}
.subtitle { text-align: center; color: #a9adb6; margin: 0.6rem 0 1.4rem; }

/* search box */
[data-testid="stForm"] { border: none; padding: 0; }
[data-testid="stTextInput"] div[data-baseweb="input"],
[data-testid="stTextInputRootElement"] {
    height: 3.4rem; border-radius: 1.7rem; background: #12151c; border: 1px solid #3a404c;
}
[data-testid="stTextInput"] div[data-baseweb="base-input"] { background: transparent; }
[data-testid="stTextInputRootElement"]:focus-within { border-color: #e8b04a; }
[data-testid="stTextInput"] input {
    padding: 0 1.4rem; font-size: 1.05rem; background: transparent;
    color: #f4f1ea; -webkit-text-fill-color: #f4f1ea; caret-color: #e8b04a;
}
[data-testid="stTextInput"] input::placeholder { color: #8d929d; -webkit-text-fill-color: #8d929d; }
[data-testid="InputInstructions"] { display: none; }

[data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]) { width: 100%; }
[data-testid="stFormSubmitButton"] { display: flex; justify-content: center; width: 100% !important; }
[data-testid="stFormSubmitButton"] button {
    border-radius: 1.4rem; padding: 0.45rem 2rem; border: none; background: #e8b04a; color: #14110a;
}
[data-testid="stFormSubmitButton"] button:hover { background: #f3c469; color: #14110a; }
[data-testid="stFormSubmitButton"] button:focus-visible { outline: 2px solid #f4f1ea; outline-offset: 2px; }

/* answer */
.st-key-answer {
    margin-top: 1rem; padding: 1.5rem 1.7rem; border-radius: 14px;
    background: rgba(15, 18, 24, 0.95); border: 1px solid #2b303a;
}
.st-key-answer p, .st-key-answer li { color: #e9e6df; font-size: 1.05rem; line-height: 1.65; }
.st-key-answer :is(h1, h2, h3, h4, strong) { color: #f4f1ea; }
.st-key-answer code { color: #e8b04a; background: #1b1f28; }
.st-key-answer blockquote, .st-key-answer blockquote p { color: #cfccc4 !important; opacity: 1; border-color: #e8b04a; }
[data-testid="stSpinner"] p, [data-testid="stAlert"] p { color: #e9e6df; }
[data-testid="stAlertContainer"] { background: #2a1517; border: 1px solid #6e3236; }
</style>
<div class="stars"></div><div class="stars-large"></div><div class="moon"></div>
"""

# The style depends on whether there is an answer to show, so reserve its place and fill it in below.
style_slot = st.empty()

st.markdown(
    '<div class="title">Ask Apollo 13</div>'
    '<div class="subtitle">Answers from the mission’s air-to-ground radio transcript</div>',
    unsafe_allow_html=True,
)

with st.form("ask", border=False):
    question = st.text_input(
        "Your question",
        placeholder="What did Lovell say about the MAIN B BUS UNDERVOLT?",
        label_visibility="collapsed",
    ).strip()
    submitted = st.form_submit_button("Ask")

asked = submitted and bool(question)

# Centered like a search page at first; moves up to make room for an answer.
style_slot.markdown(
    STYLE.replace("STARS_SMALL", star_field(170, seed=13))
    .replace("STARS_LARGE", star_field(30, seed=1970))
    .replace("TOP_SPACE", "10vh" if asked else "27vh"),
    unsafe_allow_html=True,
)

if asked:
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        st.error("GEMINI_API_KEY isn't set. Export it in your terminal, then restart the app.")
        st.stop()

    answer = None
    try:
        with st.spinner("Searching the transcript…"):
            # Imported here so the page appears before the embedding model loads.
            # Python caches the import, so the model only loads once.
            from pipeline import main

            answer = main(question)
    except Exception as error:
        st.error(f"Couldn't get an answer: {error}")
    else:
        with st.container(key="answer"):
            st.markdown(answer or "The model returned an empty answer. Try rephrasing your question.")
