# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 00:34:07 2026

@author: jeffi
"""

import re
from collections import Counter
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# 1. Download required NLTK packages
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("vader_lexicon", quiet=True)

# 2. Load the scraped CSV
df = pd.read_csv("customer_reviews.csv")
df = df.dropna(subset=["text"]).copy()

# 3. Map 1-5 star ratings to ground-truth sentiment labels
def map_rating(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df["actual_sentiment"] = df["rating"].apply(map_rating)

# 4. Run VADER sentiment analysis and convert compound score (-1 to +1) to a label
sia = SentimentIntensityAnalyzer()

def get_vader_label(text):
    score = sia.polarity_scores(str(text))["compound"]
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

df["predicted_sentiment"] = df["text"].apply(get_vader_label)

# 5. Demonstrate NLTK preprocessing: lowercase, remove punctuation/numbers, tokenize, remove stopwords, lemmatize
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", str(text).lower())  # Lowercase & keep only letters
    tokens = word_tokenize(text)                           # Tokenize into words
    cleaned = [
        lemmatizer.lemmatize(word)                         # Lemmatize to base word
        for word in tokens
        if word not in stop_words and len(word) > 2        # Remove stopwords & short noise
    ]
    return cleaned

df["cleaned_tokens"] = df["text"].apply(preprocess_text)

# 6. Print results & save to CSV
accuracy = (df["actual_sentiment"] == df["predicted_sentiment"]).mean() * 100
print(f"VADER vs. Star Rating Agreement: {accuracy:.2f}%\n")

print("Sample Output:")
print(df[["rating", "actual_sentiment", "predicted_sentiment", "cleaned_tokens"]].head(), "\n")

all_words = [word for tokens in df["cleaned_tokens"] for word in tokens]
print("Top 10 Most Common Words:", Counter(all_words).most_common(10))

df.to_csv("nlp_results.csv", index=False)
