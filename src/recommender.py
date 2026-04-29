import pandas as pd


class Recommender:

    def __init__(self, df, similarity_matrix):
        self.df = df
        self.sim = similarity_matrix
        self.indices = pd.Series(df.index, index=df['title'].str.lower())

    def recommend(self, title, top_n=10):

        title = title.lower()

        if title not in self.indices:
            return "Movie not found"

        idx = self.indices[title]

        sim_scores = list(enumerate(self.sim[idx]))

        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

        movie_indices = [i[0] for i in sim_scores]
        scores = [i[1] for i in sim_scores]

        result = self.df.iloc[movie_indices][['title']].copy()
        result['score'] = scores

        return result
