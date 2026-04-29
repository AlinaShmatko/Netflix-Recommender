import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse import hstack
from gensim.models import Word2Vec


def build_tfidf_features(df):

    tfidf_title = TfidfVectorizer(ngram_range=(2, 2), stop_words='english')
    title = tfidf_title.fit_transform(df['title_clean'])

    tfidf_cast = TfidfVectorizer(stop_words='english', min_df=2)
    cast = tfidf_cast.fit_transform(df['cast'])

    tfidf_genre = TfidfVectorizer(stop_words='english')
    genre = tfidf_genre.fit_transform(df['listed_in'])

    tfidf_desc = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    desc = tfidf_desc.fit_transform(df['description'])

    tfidf_director = TfidfVectorizer(stop_words='english')
    director = tfidf_director.fit_transform(df['director'])

    X = hstack([
        0.3 * genre,
        0.3 * desc,
        0.15 * cast,
        0.1 * director,
        0.15 * title
    ])

    return normalize(X), tfidf_desc, desc


def train_word2vec(df):
    tokens = df['tokens']

    model = Word2Vec(
        sentences=tokens,
        vector_size=100,
        window=8,
        min_count=1,
        sg=1
    )
    return model, tokens


def get_weighted_movie_vectors(tfidf_vectorizer, tfidf_matrix, model, texts):

    feature_names = tfidf_vectorizer.get_feature_names_out()
    word_to_idx = {w: i for i, w in enumerate(feature_names)}
    vectors = []
    for i, text in enumerate(texts):
        tfidf_vec = tfidf_matrix[i]
        doc_vec = []
        for word in text:
            if word in model.wv and word in word_to_idx:
                weight = tfidf_vec[0, word_to_idx[word]]
                doc_vec.append(model.wv[word] * weight)

        if len(doc_vec) == 0:
            vectors.append(np.zeros(model.vector_size))
        else:
            vectors.append(np.mean(doc_vec, axis=0))

    return normalize(np.array(vectors))
