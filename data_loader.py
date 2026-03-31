import pandas as pd
import numpy as np
import os

def load_data():
    BASE_DIR = os.path.dirname(__file__)
    file_path = os.path.join(BASE_DIR, "train.csv")

    df = pd.read_csv(file_path)

    features = [
        'LotArea', 'OverallQual', 'OverallCond', 'YearBuilt',
        'TotalBsmtSF', 'GrLivArea', 'FullBath',
        'GarageCars', 'GarageArea', 'BedroomAbvGr',
        'TotRmsAbvGrd', 'Fireplaces'
    ]

    df = df[features + ['SalePrice']].dropna()

    A = df[features].values
    b = df['SalePrice'].values.reshape(-1, 1)

    return A, b, features