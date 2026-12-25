# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 00:07:06 2026

@author: jeffi
"""

from google_play_scraper import reviews, Sort
import pandas as pd

# Fetch 500 most recent reviews for the Udemy app (com.udemy.android)
result, _ = reviews(
    "com.udemy.android",
    lang="en",
    country="us",
    sort=Sort.NEWEST,
    count=500
)

# Convert into a clean Pandas DataFrame
df = pd.DataFrame(result)[["reviewId", "userName", "score", "content", "at"]]
df = df.rename(columns={
    "reviewId": "review_id",
    "score": "rating",
    "content": "text",
    "at": "published_date"
})

df.to_csv("customer_reviews.csv", index=False, encoding="utf-8")
print(f"Saved {len(df)} reviews to customer_reviews.csv!")
print(df[["rating", "text"]].head())
