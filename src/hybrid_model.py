from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix


def build_similarity_matrix(vectors):
    return cosine_similarity(vectors)


def build_hybrid_similarity(tfidf_matrix, w2v_vectors, bert_vectors,
                            w_tfidf=0.4, w_w2v=0.3, w_bert=0.3):

    w2v_sparse = csr_matrix(w2v_vectors)
    bert_sparse = csr_matrix(bert_vectors)

    combined = hstack([
        w_tfidf * tfidf_matrix,
        w_w2v * w2v_sparse,
        w_bert * bert_sparse
    ])

    return cosine_similarity(combined)