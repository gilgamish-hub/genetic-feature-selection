import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
import numpy as np

def plot_feature_importance(X, y, feature_indices):
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np

    model = RandomForestClassifier()
    model.fit(X[:, feature_indices], y)

    importances = model.feature_importances_

    # Sort features
    sorted_idx = np.argsort(importances)[::-1]

    fig, ax = plt.subplots()
    ax.bar(range(len(importances)), importances[sorted_idx])
    ax.set_title("Feature Importance (Sorted)")
    ax.set_xlabel("Feature Rank")
    ax.set_ylabel("Importance")

    return fig   # 🔥 RETURN FIGURE (important)


def plot_fitness_history(history):
    history = [float(x) for x in history]

    plt.figure()
    plt.plot(history, marker='o')
    plt.title("GA Convergence (Fitness vs Generations)")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.grid()
    plt.show()