import pandas as pd
import re
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords', quiet=True)


def load_data(path: str):
    return pd.read_csv(path)


def clean_cast(x):
    return ' '.join([i.strip().replace(' ', '_') for i in x.split(',')[:5]])


stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    return tokens


def preprocess_data(df: pd.DataFrame):
    # --- date parsing ---
    df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')
    df['year_added'] = df['date_added'].dt.year
    df['month_added'] = df['date_added'].dt.month
    df['day_added'] = df['date_added'].dt.day

    # --- fill missing ---
    df['country'] = df['country'].fillna('')
    df['cast'] = df['cast'].fillna('')
    df['director'] = df['director'].fillna('')
    df['listed_in'] = df['listed_in'].fillna('')
    df['description'] = df['description'].fillna('')

    df['tokens'] = df['description'].fillna('').apply(clean_text)

    # --- text cleaning ---
    df['title_clean'] = df['title'].str.lower().str.strip()

    # --- cast ---
    df['cast'] = df['cast'].apply(clean_cast)

    return df

