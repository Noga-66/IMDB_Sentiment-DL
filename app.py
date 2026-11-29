"""IMDB Sentiment Analyzer UI (BiLSTM / CNN / GRU).
Put BiLSTM.keras, CNN.keras, GRU.keras in ./models and tokenizer.pkl next to this file.
Run:  streamlit run app.py
"""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from keras.models import load_model
from keras.utils import pad_sequences

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
TOKENIZER_PATH = BASE / "tokenizer.pkl"
MAX_LEN = 250

# Test-set results from the training notebook
METRICS = pd.DataFrame(
    {"Accuracy": [0.8680, 0.8882, 0.8916], "Precision": [0.8572, 0.8973, 0.8910],
     "Recall": [0.8843, 0.8776, 0.8933], "F1": [0.8705, 0.8874, 0.8921]},
    index=["BiLSTM", "CNN", "GRU"],
)

EXAMPLES = {
    "Positive": "This movie was absolutely wonderful. Great acting, a moving story and a perfect ending.",
    "Negative": "Terrible film. The plot made no sense, the acting was awful and I wouldn't recommend it to anyone.",
    "Mixed": "The visuals were beautiful but the story dragged and the characters felt flat.",
}


def clean_text(text: str) -> str:
    """Exactly the cleaning used in the notebook."""
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.lower()
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


st.set_page_config(page_title="IMDB Sentiment Analyzer", page_icon="🎬", layout="centered")

st.html("""
<style>
@keyframes rise-in {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

.st-key-analyze_button button,
[class*="st-key-example_"] button {
    transition: transform 180ms ease, box-shadow 180ms ease;
}

.st-key-analyze_button button:not(:disabled):hover,
[class*="st-key-example_"] button:not(:disabled):hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(49, 51, 63, 0.16);
}

div[class*="st-key-result_"] {
    animation: rise-in 420ms ease both;
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        scroll-behavior: auto !important;
        transition-duration: 0.01ms !important;
    }
}
</style>
""")


@st.cache_resource
def get_tokenizer():
    with open(TOKENIZER_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def get_model(path: str):
    return load_model(path, compile=False)


def predict(model, tokenizer, text: str) -> float:
    seq = tokenizer.texts_to_sequences([clean_text(text)])
    x = pad_sequences(seq, maxlen=MAX_LEN, padding="post")  # same as training
    return float(model.predict(x, verbose=0)[0][0])


model_files = sorted(MODELS_DIR.glob("*.keras"))
names = [p.stem for p in model_files]

st.title("🎬 IMDB Sentiment Analyzer")
st.caption("Write a movie review in English and compare what BiLSTM, CNN and GRU think of it.")

tab_try, tab_perf = st.tabs(["Try it", "Model performance"])

with tab_try:
    if not model_files:
        st.error("No .keras files found in ./models")
        st.stop()

    chosen = st.multiselect("Models", names, default=names)
    threshold = st.slider("Positive threshold", 0.05, 0.95, 0.5, 0.05)

    st.session_state.setdefault("text", "")
    cols = st.columns(len(EXAMPLES))
    for col, (label, txt) in zip(cols, EXAMPLES.items()):
        if col.button(f"Example: {label}", use_container_width=True, key=f"example_{label.lower()}"):
            st.session_state.text = txt

    text = st.text_area("Review", key="text", height=160, placeholder="Type or paste a review…")

    if st.button("Analyze", type="primary", disabled=not text.strip() or not chosen, key="analyze_button"):
        tok = get_tokenizer()
        if not clean_text(text):
            st.warning("The text has no English letters after cleaning.")
        else:
            with st.spinner("Running models…"):
                rows = [(n, predict(get_model(str(MODELS_DIR / f"{n}.keras")), tok, text)) for n in chosen]

            st.subheader("Results")
            for name, p in rows:
                pos = p >= threshold
                conf = p if pos else 1 - p
                with st.container(border=True, key=f"result_{name.lower()}"):
                    c1, c2 = st.columns([2, 1])
                    c1.markdown(f"**{name}**")
                    c2.markdown("🟢 Positive" if pos else "🔴 Negative")
                    st.progress(min(max(p, 0.0), 1.0), text=f"P(positive) = {p:.3f} · confidence {conf:.1%}")

            if len(rows) > 1:
                votes = sum(p >= threshold for _, p in rows)
                verdict = "Positive" if votes * 2 > len(rows) else "Negative" if votes * 2 < len(rows) else "Tie"
                st.info(f"Majority vote: **{verdict}** ({votes}/{len(rows)} positive) · "
                        f"mean P(positive) = {np.mean([p for _, p in rows]):.3f}")

with tab_perf:
    st.write("Test set: 9,917 reviews (stratified 20% split).")
    st.dataframe(METRICS.style.format("{:.4f}").highlight_max(axis=0, color="#cfe8cf"), use_container_width=True)
    st.bar_chart(METRICS)
    st.caption("GRU scored highest on all metrics except precision (CNN).")
