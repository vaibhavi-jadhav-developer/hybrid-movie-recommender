import pandas as pd
import random

df = pd.read_csv('data/cleaned_data.csv')

genre_cols = [f'genre_{i}' for i in range(19)]
item_genres = df[['item_id'] + genre_cols].drop_duplicates().set_index('item_id')

test_df = df.groupby('user_id').tail(1).copy()
train_df = df.drop(test_df.index)

print('Generating negative samples with GENRE metadata. This might take 10-20 seconds...')

user_interacted_items = df.groupby('user_id')['item_id'].apply(set).to_dict()
num_items = df['item_id'].nunique()

train_data = []
num_negatives = 4 

for row in train_df.itertuples():
    user = row.user_id
    item = row.item_id
    
    genres = [getattr(row, col) for col in genre_cols]
    train_data.append([user, item, 1] + genres)
    
    for _ in range(num_negatives):
        while True:
            neg_item = random.randint(0, num_items - 1)
            if neg_item not in user_interacted_items[user]:
                break
                
        if neg_item in item_genres.index:
            neg_genres = item_genres.loc[neg_item].tolist()
        else:
            neg_genres = [0] * 19
            
        train_data.append([user, neg_item, 0] + neg_genres)

columns = ['user_id', 'item_id', 'interaction'] + genre_cols
final_train_df = pd.DataFrame(train_data, columns=columns)

final_train_df.to_csv('data/train_data.csv', index=False)
test_df.to_csv('data/test_data.csv', index=False)

print(f'Training Data size: {len(final_train_df)} rows')
print(f'Test Data size: {len(test_df)} rows')
print("Success! Hybrid 'train_data.csv' and 'test_data.csv' are ready for Deep Learning.")

