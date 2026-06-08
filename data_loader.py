import pandas as pd
import numpy as np

DATA_PATH = "data/emotions.csv"

def load_data():
    # Read without header, then assign 'label' to last column
    df = pd.read_csv(DATA_PATH, comment='#', header=None)
    # Last column is the label
    df = df.rename(columns={df.columns[-1]: 'label'})
    return df

def get_feature_columns(df):
    return [col for col in df.columns if col != 'label']

def get_label_distribution(df):
    return df['label'].value_counts()

def map_to_fatigue(label):
    mapping = {
        'NEGATIVE': 'High Fatigue',
        'NEUTRAL':  'Mild Fatigue',
        'POSITIVE': 'Alert'
    }
    return mapping.get(str(label).strip(), 'Unknown')

if __name__ == "__main__":
    df = load_data()
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nLabel distribution:\n{get_label_distribution(df)}")
    print(f"\nFatigue mapping:")
    for label in ['POSITIVE','NEUTRAL','NEGATIVE']:
        print(f"  {label} -> {map_to_fatigue(label)}")
