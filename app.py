import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))


@st.cache_resource
def load_model():
    return joblib.load("model/model.pkl"), joblib.load("model/tfidf.pkl")


model, tfidf = load_model()


def strip_source_tag(text):
    return re.sub(r"^.{0,80}?\(Reuters\)\s*-?\s*", "", text)


def clean_text(text):
    text = strip_source_tag(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = []
    for w in text.split():
        if w not in stop_words and w != "reuters":
            words.append(w)
    return " ".join(words)


st.title("Fake News Detector")
st.write("Paste a news article (headline and body) and the model will classify it as real or fake.")

text = st.text_area("Article text", height=250)

if st.button("Check article"):
    if len(text.split()) < 30:
        st.warning("Please paste a longer article (at least 30 words) for a reliable result.")
    else:
        vec = tfidf.transform([clean_text(text)])
        proba = model.predict_proba(vec)[0]      # [P(fake), P(real)]
        is_real = proba[1] >= 0.5

        if is_real:
            st.success(f"Prediction: REAL  (confidence {proba[1]:.1%})")
        else:
            st.error(f"Prediction: FAKE  (confidence {proba[0]:.1%})")

        names = tfidf.get_feature_names_out()
        cols = vec.nonzero()[1]
        contrib = {names[i]: vec[0, i] * model.coef_[0][i] for i in cols}
        ranked = sorted(contrib.items(), key=lambda kv: kv[1])

        st.subheader("Why this prediction?")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Words pointing to FAKE**")
            for w, v in ranked[:8]:
                if v < 0:
                    st.write(f"- {w}")
        with col2:
            st.write("**Words pointing to REAL**")
            for w, v in ranked[::-1][:8]:
                if v > 0:
                    st.write(f"- {w}")

st.caption("This model learned the writing patterns of its training data (mostly 2016-2017 US political news). It does not fact-check claims.")
