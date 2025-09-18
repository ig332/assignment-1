
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def load_data():
    print("Loading dataset...")

    df = pd.read_csv('./house-prices-advanced-regression-techniques/train.csv')
    
    print("Dataset Shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())
    
    # Check for the selected features
    selected_features = ['LotArea', 'MasVnrArea', '1stFlrSF', 'Street', 'Condition1', 'Neighborhood']
    print(f"\nSelected features present in dataset: {[col for col in selected_features if col in df.columns]}")
    
    return df


def plot_data(df):
  # Create two subplots
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

  # 1. Continuous Feature: LotArea
  ax1.hist(df['LotArea'], bins=30)
  ax1.set_xlabel('LotArea')
  ax1.set_ylabel('Frequency')
  ax1.set_title('LotArea Distribution')

  # 2. Categorical Feature: Neighborhood  
  neighborhood_counts = df['Neighborhood'].value_counts()
  ax2.bar(range(len(neighborhood_counts)), neighborhood_counts.values)
  ax2.set_xlabel('Neighborhoods')
  ax2.set_ylabel('Count')
  ax2.set_title('Neighborhood Distribution')
  ax2.set_xticks(range(len(neighborhood_counts)))
  ax2.set_xticklabels(neighborhood_counts.index, rotation=90)

  plt.tight_layout()
  plt.show()


  if __name__ == "__main__":
    df = load_data()
    plot_data(df)