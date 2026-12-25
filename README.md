# Customer Review Extraction & NLTK Sentiment Analysis

An end-to-end Python NLP pipeline that extracts real customer reviews from the Google Play Store and performs text preprocessing and rule-based sentiment analysis using **NLTK**.

## 📌 Project Overview
1. **Data Collection (`scrape_reviews.py`):** Uses `google-play-scraper` to fetch 500 recent user reviews and 1–5 star ratings for the Udemy Android app (`com.udemy.android`).
2. **Ground-Truth Mapping (`sentiment_analysis.py`):** Maps user star ratings (`1–2` = Negative, `3` = Neutral, `4–5` = Positive) to evaluate model performance.
3. **Sentiment Scoring:** Applies NLTK's **VADER (`SentimentIntensityAnalyzer`)** on raw review text to preserve punctuation and capitalization cues, converting compound polarity scores (`-1` to `+1`) into sentiment labels.
4. **NLTK Text Preprocessing:** Cleans review text via lowercasing, regex punctuation/number removal, word tokenization (`word_tokenize`), stopword filtering (`stopwords`), and lemmatization (`WordNetLemmatizer`) to extract top customer keywords.

## 📊 Key Results
* **Dataset Size:** 500 English customer reviews
* **VADER vs. Star Rating Agreement:** **70.40%**
* **Top Lemmatized Keywords:** `course` (264), `app` (209), `video` (134), `udemy` (105), `good` (85), `learning` (84), `great` (51), `issue` (48), `learn` (45), `platform` (45)

## 🛠️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd customer-review-sentiment-nlp
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the review scraper:**
   ```bash
   python scrape_reviews.py
   ```
   *Generates `customer_reviews.csv` with review text, ratings, and timestamps.*

4. **Run the NLTK preprocessing & sentiment pipeline:**
   ```bash
   python sentiment_analysis.py
   ```
   *Outputs evaluation accuracy, top 10 keywords, and saves the labeled dataset to `nlp_results.csv`.*

## 🧰 Tech Stack
* **Python 3**
* **NLTK** (`VADER`, `punkt_tab`, `stopwords`, `WordNetLemmatizer`)
* **Pandas**
* **google-play-scraper**


