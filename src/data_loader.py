import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path = 'data/spam.csv'):

    df = pd.read_csv(path, encoding='latin-1')

    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[['v1', 'v2']]
        df.columns = ['label', 'text']

    df['label'] = df['label'].map({'ham': 0, 'spam': 1}).astype(int)

    X = df['text'].astype(str)
    y = df['label']

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)