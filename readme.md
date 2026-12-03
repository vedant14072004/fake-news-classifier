# Fake News Detector (Fake vs Real News Classification)

A machine learning project that classifies news articles as **real** or **fake** using NLP, with a Streamlit web app that also explains which words drove each prediction.

**Author:** Vedant S. Pardhi | [GitHub](https://github.com/vedant14072004)

## Results

| Model | Accuracy | F1-score |
|---|---|---|
| Logistic Regression (final) | 98.45% | 0.986 |
| Multinomial Naive Bayes | 95.01% | 0.954 |

Test set: 7,821 articles (20% stratified split). The final model made 121 errors: 84 fake articles predicted as real and 37 real articles predicted as fake.

![Confusion matrix](confusion_matrix.png)

## Dataset

[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle (`Fake.csv` and `True.csv`, 44,898 articles). Download the two CSV files and place them in a `data/` folder.

## Pipeline

1. **Combine and label** the two files (0 = fake, 1 = real).
2. **Remove data leakage:**
   - Dropped the `subject` and `date` columns, which differ systematically between the two classes.
   - Removed the `(Reuters)` source tag from real articles, which a model could use as a shortcut.
   - Removed duplicate articles (44,898 down to 39,105), so copies cannot appear in both train and test sets.
3. **Clean text** with NLTK: lowercase, remove URLs and non-letters, remove stopwords.
4. **TF-IDF** vectorization (50,000 features, unigrams and bigrams), fitted on the training set only.
5. **Train and compare** Logistic Regression and Naive Bayes.
6. **Evaluate** with accuracy, F1, precision, recall and a confusion matrix.
7. **Explain predictions** in the app using the Logistic Regression word weights.

## What the model learned

The top-weighted words show that the model mostly detects **writing style**, not factual truth:

- Real-news signals: `said`, `told`, `spokesman`, `statement`, `minister`, weekdays (wire-service reporting style).
- Fake-news signals: `video`, `via`, `image`, `featured image`, `watch` (blog and web formatting).

## Limitations

- The model does not fact-check claims. It recognizes the style of its training data.
- The training data is mostly US political news from 2016-2017, so articles on other topics, regions, or writing styles may be classified wrongly.
- High confidence does not mean an article is true.

## Run it locally

```bash
git clone <your-repo-url>
cd fake-news-classifier
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained model (`model/model.pkl`) and vectorizer (`model/tfidf.pkl`) are included. To retrain, put the dataset in `data/` and run the notebook.

## Project structure

```
fake-news-classifier/
  app.py                       Streamlit app
  fake_news_classifier.ipynb   Cleaning, training, evaluation
  model/                       Saved model and TF-IDF vectorizer
  confusion_matrix.png         Evaluation figure
  requirements.txt
  README.md
```

## Tools used

Python, pandas, NumPy, NLTK, scikit-learn, Matplotlib, Seaborn, Streamlit, joblib.
