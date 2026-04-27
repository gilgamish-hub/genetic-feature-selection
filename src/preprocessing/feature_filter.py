import numpy as np
from sklearn.feature_selection import mutual_info_classif


def filter_features(X, y, top_k=20):
    """
    Select top-k important features using Mutual Information
    """
    scores = mutual_info_classif(X, y)

    # Get indices of top features
    top_indices = np.argsort(scores)[-top_k:]

    return top_indices