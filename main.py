from src.data_preprocessing import load_data, preprocess_data
from src.features import build_tfidf_features, train_word2vec, get_weighted_movie_vectors
from src.bert_features import build_bert_embeddings
from src.hybrid_model import build_similarity_matrix, build_hybrid_similarity
from src.recommender import Recommender


def main():
    df = load_data("data/netflix_titles.csv")
    df = preprocess_data(df)

    # ===== TF-IDF =====
    tfidf_matrix, tfidf_vectorizer, desc_matrix = build_tfidf_features(df)

    # ===== Word2Vec =====
    w2v_model, tokens = train_word2vec(df)
    w2v_vectors = get_weighted_movie_vectors(
        tfidf_vectorizer,
        desc_matrix,
        w2v_model,
        tokens)

    # ===== BERT =====
    bert_vectors = build_bert_embeddings(df)

    # ===== Similarities =====
    sim_tfidf = build_similarity_matrix(tfidf_matrix)
    sim_w2v = build_similarity_matrix(w2v_vectors)
    sim_bert = build_similarity_matrix(bert_vectors)

    sim_hybrid = build_hybrid_similarity(
        tfidf_matrix,
        w2v_vectors,
        bert_vectors)

    # ===== Recommenders =====
    rec_tfidf = Recommender(df, sim_tfidf)
    rec_w2v = Recommender(df, sim_w2v)
    rec_bert = Recommender(df, sim_bert)
    rec_hybrid = Recommender(df, sim_hybrid)

    query = "House Party"

    print("\n===== TF-IDF =====")
    print(rec_tfidf.recommend(query))

    print("\n===== Word2Vec =====")
    print(rec_w2v.recommend(query))

    print("\n===== BERT =====")
    print(rec_bert.recommend(query))

    print("\n===== HYBRID =====")
    print(rec_hybrid.recommend(query))


if __name__ == "__main__":
    main()