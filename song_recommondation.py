import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# LOAD DATASET
# =====================================================

songs = pd.read_csv("Telugu_songs.csv")

songs.columns = songs.columns.str.strip()

# =====================================================
# CLEAN DATA
# =====================================================

text_columns = [
    "song_name",
    "singer",
    "language",
    "mode",
    "key"
]

for col in text_columns:
    songs[col] = songs[col].fillna("").astype(str)

numeric_columns = [
    "duration",
    "danceability",
    "acousticness",
    "energy",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "Valence",
    "time_signature",
    "popularity",
    "Stream"
]

for col in numeric_columns:
    songs[col] = pd.to_numeric(songs[col], errors="coerce").fillna(0)

songs = songs[songs["song_name"].str.strip() != ""]
songs.reset_index(drop=True, inplace=True)

# =====================================================
# CREATE FEATURES
# =====================================================

songs["combined_features"] = (

    songs["song_name"] + " " +
    songs["song_name"] + " " +
    songs["song_name"] + " " +

    songs["singer"] + " " +
    songs["singer"] + " " +

    songs["language"] + " " +

    songs["popularity"].astype(str) + " " +

    songs["danceability"].round(2).astype(str) + " " +
    songs["energy"].round(2).astype(str) + " " +
    songs["Valence"].round(2).astype(str)

)

# =====================================================
# TF-IDF
# =====================================================

vectorizer = TfidfVectorizer(stop_words="english")

feature_vectors = vectorizer.fit_transform(
    songs["combined_features"]
)

# =====================================================
# COSINE SIMILARITY
# =====================================================

similarity = cosine_similarity(feature_vectors)

# =====================================================
# RECOMMEND FUNCTION
# =====================================================

def recommend(song_name):

    song_name = song_name.strip().lower()

    titles = songs["song_name"].str.strip().str.lower()

    matches = songs[titles.str.contains(song_name, regex=False)]

    if matches.empty:
        print("\nSong Not Found!")
        return

    song_index = matches.index[0]

    if matches.empty:
        print("\nSong Not Found!")
        return

    song_index = matches.index[0]

    similarity_scores = list(enumerate(similarity[song_index]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    print("\n")
    print("=" * 90)
    print("TOP 10 RECOMMENDED SONGS")
    print("=" * 90)

    count = 0

    for index, score in similarity_scores:

        if index == song_index:
            continue

        print(f"\n{count+1}. {songs.iloc[index]['song_name']}")
        print(f"Singer      : {songs.iloc[index]['singer']}")
        print(f"Language    : {songs.iloc[index]['language']}")
        print(f"Popularity  : {songs.iloc[index]['popularity']}")
        print(f"Duration    : {songs.iloc[index]['duration']}")
        print(f"Danceability: {songs.iloc[index]['danceability']}")
        print(f"Energy      : {songs.iloc[index]['energy']}")
        print(f"Valence     : {songs.iloc[index]['Valence']}")
        print(f"Similarity  : {score:.3f}")
        print("-" * 90)

        count += 1

        if count == 10:
            break

# =====================================================
# MAIN
# =====================================================

print("=" * 60)
print("        TELUGU SONG RECOMMENDATION SYSTEM")
print("=" * 60)

while True:

    song = input("\nEnter Song Name (or 'exit'): ")

    if song.lower() == "exit":
        print("\nThank you for using the Song Recommendation System!")
        break

    recommend(song)