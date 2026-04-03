import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import sigmoid_kernel
import os

def run_recommendation_system():
    # 1. Load the datasets
    print("Loading datasets...")
    if not os.path.exists("tmdb_5000_credits.csv") or not os.path.exists("tmdb_5000_movies.csv"):
        print("Error: Dataset files not found in the current directory.")
        return

    credits = pd.read_csv("tmdb_5000_credits.csv")
    movies = pd.read_csv("tmdb_5000_movies.csv")

    print(f"Credits Shape: {credits.shape}")
    print(f"Movies Shape: {movies.shape}")

    # 2. Merge datasets
    # Credits has 'movie_id', Movies has 'id'
    credits_column_renamed = credits.rename(columns={"movie_id": "id"})
    movies_merge = movies.merge(credits_column_renamed, on='id')

    # 3. Data Cleaning
    print("Cleaning data...")
    # Dropping unnecessary columns as per the tutorial
    # Note: 'title_x' and 'title_y' appear after merge because both dfs had 'title'
    movies_cleaned = movies_merge.drop(columns=['homepage', 'title_x', 'title_y', 'status', 'production_countries'])
    
    # Filling NaNs in overview with empty strings to avoid errors in vectorization
    movies_cleaned['overview'] = movies_cleaned['overview'].fillna('')

    # 4. Content-Based Recommendation Logic
    print("Building TF-IDF matrix...")
    # Initializing TfidfVectorizer
    tfv = TfidfVectorizer(min_df=3,  max_features=None, 
                strip_accents='unicode', analyzer='word', token_pattern=r'\w{1,}',
                ngram_range=(1, 3),
                stop_words='english')

    # Fitting the TF-IDF on the 'overview' text
    tfv_matrix = tfv.fit_transform(movies_cleaned['overview'])
    print(f"TF-IDF Matrix Shape: {tfv_matrix.shape}")

    # Compute the sigmoid kernel
    print("Computing Sigmoid Kernel...")
    sig = sigmoid_kernel(tfv_matrix, tfv_matrix)

    # Reverse mapping of indices and movie titles
    indices = pd.Series(movies_cleaned.index, index=movies_cleaned['original_title']).drop_duplicates()

    # 5. Recommendation Function
    def give_recommendations(title, sig=sig):
        # Check if movie exists in the dataset
        if title not in indices:
            return f"Movie '{title}' not found in the database."
            
        # Get the index corresponding to original_title
        idx = indices[title]

        # Get the pairwise similarity scores
        sig_scores = list(enumerate(sig[idx]))

        # Sort the movies based on similarity scores
        sig_scores = sorted(sig_scores, key=lambda x: x[1], reverse=True)

        # Scores of the 10 most similar movies (excluding the movie itself)
        sig_scores = sig_scores[1:11]

        # Movie indices
        movie_indices = [i[0] for i in sig_scores]

        # Top 10 most similar movies
        return movies_cleaned['original_title'].iloc[movie_indices]

    # 6. Testing the system
    test_movie = 'Avatar'
    print(f"\nRecommendations for '{test_movie}':")
    print(give_recommendations(test_movie))

    test_movie_2 = 'Spy Kids'
    print(f"\nRecommendations for '{test_movie_2}':")
    print(give_recommendations(test_movie_2))

if __name__ == "__main__":
    run_recommendation_system()
