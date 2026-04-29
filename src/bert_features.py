from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize


def build_bert_embeddings(df):
    model = SentenceTransformer('all-MiniLM-L6-v2')

    embeddings = model.encode(
        df['description'].tolist(),
        show_progress_bar=True
    )

    return normalize(embeddings)

