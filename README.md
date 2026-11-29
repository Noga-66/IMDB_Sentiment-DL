# 🎬 IMDB Sentiment Analyzer

Streamlit app that classifies movie reviews as positive/negative using three models
(BiLSTM, CNN, GRU) trained on the IMDB 50K dataset. GRU is the best (F1 = 0.892).

live link (https://imbdapp.streamlit.app/)
## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this repo to GitHub.
2. Go to https://imbdapp.streamlit.app/ → **Create app** → pick this repo, branch `main`, file `app.py`.
3. In **Advanced settings** choose **Python 3.12**, then Deploy.

## Structure
```
app.py            UI + inference (same text cleaning as training)
tokenizer.pkl     Keras Tokenizer (20k words, <OOV>)
models/*.keras    BiLSTM, CNN, GRU
```
