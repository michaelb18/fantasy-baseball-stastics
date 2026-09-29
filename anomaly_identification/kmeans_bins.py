import pandas as pd
from sklearn.cluster import KMeans


def kmeans_categorize(
    df: pd.DataFrame,
    column: str,
    n: int = 5,
    new_column: str | None = None,
    start_at_one: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Partition a dataframe column into n numerical categories via KMeans.

    Adds a new column with cluster labels (0..n-1, or 1..n if start_at_one).
    Returns a copy; the original dataframe is not modified.

    Args:
        df: Input dataframe.
        column: Name of the numeric column to cluster on.
        n: Number of categories/centroids.
        new_column: Name of the added column. Defaults to f"{column}_kmeans".
        start_at_one: Label clusters 1..n instead of 0..n-1.
        seed: Random seed for reproducibility.
    """
    labels = start_at_one and 1 or 0
    out = df.copy()
    km = KMeans(n_clusters=n, random_state=seed, n_init="auto").fit(
        out[[column]]
    )
    centroid_ranks = km.cluster_centers_.flatten().argsort().argsort()
    out[new_column or f"{column}_kmeans"] = centroid_ranks[km.labels_] + labels
    return out