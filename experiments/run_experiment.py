# ===============================
# 🚀 GA Feature Selection - Main Experiment
# ===============================

import numpy as np

from src.preprocessing.data_loader import (
    download_kaggle_dataset,
    load_dataset
)

from src.preprocessing.feature_filter import filter_features
from src.ga.genetic_algorithm import GeneticAlgorithm
from src.models.model_evaluator import evaluate_models

from src.visualization.plots import (
    plot_feature_importance,
    plot_fitness_history
)


def main():

    # ===============================
    # 📥 Step 1: Download Dataset
    # ===============================
    dataset_name = "uciml/breast-cancer-wisconsin-data"
    download_kaggle_dataset(dataset_name)

    # ===============================
    # 📊 Step 2: Load Dataset
    # ===============================
    X, y = load_dataset("data.csv", "diagnosis")

    print("\nOriginal Shape:", X.shape)

    # ===============================
    # 🧠 Step 3: Hybrid Feature Selection (Filter)
    # ===============================
    top_k = 20
    filtered_indices = filter_features(X, y, top_k=top_k)

    X_filtered = X[:, filtered_indices]

    print("After Filter Shape:", X_filtered.shape)

    # ===============================
    # 🧬 Step 4: Run Genetic Algorithm
    # ===============================
    ga = GeneticAlgorithm(
        X_filtered,
        y,
        population_size=10,
        generations=5,
        mutation_rate=0.02
    )

    best_chromosome, best_fitness, history = ga.run()

    # ===============================
    # 📌 Step 5: Final Selected Features
    # ===============================
    selected_local_indices = np.where(best_chromosome == 1)[0]
    final_features = filtered_indices[selected_local_indices]

    print("\n===============================")
    print("✅ FINAL RESULTS")
    print("===============================")

    print("Best Fitness:", best_fitness)
    print("Selected Feature Indices:", final_features)
    print("Number of Selected Features:", len(final_features))

    # ===============================
    # 🤖 Step 6: Model Comparison (AutoML)
    # ===============================
    X_selected = X[:, final_features]

    results = evaluate_models(X_selected, y)

    print("\n===============================")
    print("🤖 MODEL COMPARISON")
    print("===============================")

    for model, score in results.items():
        print(f"{model}: {score:.4f}")

    # 🔥 Print Best Model
    best_model = max(results, key=results.get)
    print("\n🏆 Best Model:", best_model, "Score:", results[best_model])

    # ===============================
    # 📈 Step 7: Fitness History
    # ===============================
    clean_history = [float(x) for x in history]
    print("\nFitness History:", clean_history)

    # ===============================
    # 📊 Step 8: Visualizations
    # ===============================
    plot_feature_importance(X, y, final_features)
    plot_fitness_history(history)


# ===============================
# ▶️ Run
# ===============================
if __name__ == "__main__":
    main()