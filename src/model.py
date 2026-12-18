import numpy as np
import pandas as pd

from src.data import (
    FEATURE_SCALES,
    FEATURE_SPECS,
    SEGMENT_CENTROIDS,
    SEGMENT_RECOMMENDATIONS,
)


def classify_customer(
    recency: float,
    freq: float,
    monetary: float,
    views: float,
    carts: float,
    conv: float,
) -> tuple[str, dict[str, float]]:
    """Classify a customer profile using Euclidean distance in log1p space to segment centroids."""
    vec = np.array(
        [
            np.log1p(recency),
            np.log1p(freq),
            np.log1p(monetary),
            np.log1p(views),
            np.log1p(carts),
            np.log1p(conv),
        ]
    )
    distances = {
        name: float(np.linalg.norm((vec - centroid) / FEATURE_SCALES))
        for name, centroid in SEGMENT_CENTROIDS.items()
    }
    best = min(distances, key=distances.get)
    return best, distances


def classify_dataframe(df: pd.DataFrame, col_mapping: dict[str, str]) -> pd.DataFrame:
    """Classify rows of a user DataFrame using only the mapped feature columns."""
    active_indices = [i for i, (key, _, _, _) in enumerate(FEATURE_SPECS) if key in col_mapping]
    selected_cols = [col_mapping[FEATURE_SPECS[i][0]] for i in active_indices]

    numeric_df = df[selected_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_mask = numeric_df.notna().all(axis=1)

    result = df.copy()
    result["Predicted Segment"] = "Insufficient Data"
    result["Recommended Action"] = "Missing or non-numeric values in mapped feature columns."

    if not valid_mask.any():
        return result

    vals = np.clip(numeric_df.loc[valid_mask].to_numpy(dtype=float), 0.0, None)
    log_vals = np.log1p(vals)
    scales = FEATURE_SCALES[active_indices]

    seg_names = list(SEGMENT_CENTROIDS.keys())
    dist_matrix = np.column_stack(
        [
            np.linalg.norm((log_vals - SEGMENT_CENTROIDS[name][active_indices]) / scales, axis=1)
            for name in seg_names
        ]
    )
    best_idx = np.argmin(dist_matrix, axis=1)
    predicted = [seg_names[idx] for idx in best_idx]

    result.loc[valid_mask, "Predicted Segment"] = predicted
    result.loc[valid_mask, "Recommended Action"] = [SEGMENT_RECOMMENDATIONS[p] for p in predicted]
    return result
