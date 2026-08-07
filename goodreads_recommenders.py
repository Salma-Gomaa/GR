import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_data(path="books.csv"):
    df = pd.read_csv(path, on_bad_lines='skip')
    return df


def popularity_recommender(df, top_n=10, quantile=0.90):
    C = df['average_rating'].mean()
    m = df['ratings_count'].quantile(quantile)

    qualified = df[df['ratings_count'] >= m].copy()

    def weighted_rating(row, m=m, C=C):
        v = row['ratings_count']
        R = row['average_rating']
        return (v / (v + m) * R) + (m / (v + m) * C)

    qualified['weighted_rank'] = qualified.apply(weighted_rating, axis=1)
    qualified = qualified.sort_values('weighted_rank', ascending=False)

    return qualified[['title', 'authors', 'average_rating', 'ratings_count', 'weighted_rank']].head(top_n)


def content_based_recommender(df, title, top_n=10):
    df = df.dropna(subset=['authors']).reset_index(drop=True)

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['authors'])

    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    indices = pd.Series(df.index, index=df['title']).drop_duplicates()

    idx = indices[title]
    if isinstance(idx, pd.Series):
        idx = idx.iloc[0]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n + 1]

    book_indices = [i[0] for i in sim_scores]

    return df[['title', 'authors']].iloc[book_indices]


def main():
    df = load_data()

    print("Top books by popularity:")
    popular_books = popularity_recommender(df, top_n=10)
    print(popular_books)

    sample_title = df['title'].iloc[0]
    print(f"\nBooks similar in content to '{sample_title}':")
    similar_books = content_based_recommender(df, sample_title, top_n=10)
    print(similar_books)

    return popular_books, similar_books


if __name__ == "__main__":
    main()
