from src.preprocessing.data_loader import download_kaggle_dataset, load_dataset
from src.preprocessing.feature_filter import filter_features
from src.ga.genetic_algorithm import GeneticAlgorithm
from src.models.model_evaluator import evaluate_models

import numpy as np


datasets = [
    ("uciml/breast-cancer-wisconsin-data", "data.csv", "diagnosis"),
    ("fedesoriano/heart-failure-prediction", "heart.csv", "HeartDisease")
]


for name, file, target in datasets:

    print(f"\n🚀 Running for dataset: {name}")

    download_kaggle_dataset(name)
    X, y = load_dataset(file, target)

    filtered = filter_features(X, y, top_k=20)
    X_filtered = X[:, filtered]

    ga = GeneticAlgorithm(X_filtered, y, generations=5)
    best_chromosome, best_fitness, _ = ga.run()

    final_features = filtered[np.where(best_chromosome == 1)[0]]

    X_selected = X[:, final_features]
    results = evaluate_models(X_selected, y)

    print("Final Features:", len(final_features))
    print("Results:", results)