import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

def fitness_function(X, y, chromosome):
    selected_indices = np.where(chromosome == 1)[0]

    # Avoid empty feature set
    if len(selected_indices) == 0:
        return 0

    X_subset = X[:, selected_indices]

    model = LogisticRegression(max_iter=1000)

    # 🔥 Cross-validation (robust fitness)
    scores = cross_val_score(model, X_subset, y, cv=5, scoring='accuracy')

    accuracy = scores.mean()

    feature_ratio = len(selected_indices) / X.shape[1]

    # 🔥 Multi-objective fitness
    fitness = 0.7 * accuracy + 0.3 * (1 - feature_ratio)

    return fitness