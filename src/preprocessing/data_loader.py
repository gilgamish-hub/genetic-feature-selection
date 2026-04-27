import os
import zipfile
import subprocess

DATA_DIR = "data/raw"

def download_kaggle_dataset(dataset_name):
    """
    dataset_name example:
    'uciml/breast-cancer-wisconsin-data'
    """

    os.makedirs(DATA_DIR, exist_ok=True)

    print("Downloading dataset from Kaggle...")

    command = f"python -m kaggle.cli datasets download -d {dataset_name} -p {DATA_DIR}"

    subprocess.run(command, shell=True)

    # Extract zip files
    for file in os.listdir(DATA_DIR):
        if file.endswith(".zip"):
            zip_path = os.path.join(DATA_DIR, file)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(DATA_DIR)

            os.remove(zip_path)

    print("Dataset ready!")

import pandas as pd
import numpy as np
import os
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def load_dataset(file_name, target_column):
    file_path = os.path.join("data/raw", file_name)

    df = pd.read_csv(file_path)

    # 🔥 Drop unnecessary columns (very important)
    df = df.drop(columns=["id"], errors="ignore")
    df = df.drop(columns=[col for col in df.columns if "Unnamed" in col], errors="ignore")

    # 🔥 Convert target to numeric if needed
    if df[target_column].dtype == "object":
        df[target_column] = df[target_column].map({"M": 1, "B": 0})

    X = df.drop(columns=[target_column]).values
    y = df[target_column].values

    # 🔥 Handle missing values
    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)

    # 🔥 Feature scaling (VERY IMPORTANT for Logistic Regression)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, y