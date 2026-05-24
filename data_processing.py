import pandas as pd

columns = ['user_id', 'item_id', 'rating', 'timestamp']
df = pd.read_csv('data/u.data', sep='\t', names=columns)
df['interaction'] = 1

item_cols = ['item_id', 'title', 'release_date', 'video_release_date', 'imdb_url'] + [f'genre_{i}' for i in range(19)]
movies = pd.read_csv('data/ml-100k/u.item', sep='|', names=item_cols, encoding='latin-1')

genre_columns = [f'genre_{i}' for i in range(19)]
movies_subset = movies[['item_id'] + genre_columns]

df = pd.merge(df, movies_subset, on='item_id', how='left')

df['user_id'] = df['user_id'].astype('category').cat.codes
df['item_id'] = df['item_id'].astype('category').cat.codes

final_columns = ['user_id', 'item_id', 'interaction', 'timestamp'] + genre_columns
df = df[final_columns]
df = df.sort_values(by=['user_id', 'timestamp'])

df.to_csv('data/cleaned_data.csv', index=False)

print(f"Total Unique Users: {df['user_id'].nunique()}")
print(f"Total Unique Movies: {df['item_id'].nunique()}")
print("Success! Cleaned HYBRID data saved to 'data/cleaned_data.csv'")
print("\nFirst 5 rows (Notice the 19 new genre columns!):")
print(df.head())
