import numpy as np
import pandas as pd

from scipy import sparse


def preprocess_transactions(
    df: pd.DataFrame,
    preprocessor
) -> np.ndarray:
    """
    Transform feature-engineered transactions
    using the saved fitted preprocessor.
    """

    # Apply fitted preprocessing pipeline
    processed = preprocessor.transform(df)

    # Match the representation used during training
    if sparse.issparse(processed):

        processed = (
            processed
            .astype(np.float32)
            .toarray()
        )

    else:

        processed = np.asarray(
            processed,
            dtype=np.float32
        )

    # Validate transformed values
    if not np.isfinite(processed).all():

        raise ValueError(
            "Preprocessed data contains invalid values."
        )

    return processed