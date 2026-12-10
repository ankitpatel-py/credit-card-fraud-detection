import math

import joblib
import pandas as pd

from src.config import MODEL_PATH

from monitoring.config import (
    REFERENCE_PATH,
    MONITORED_FEATURES
)

from monitoring.build_reference import file_sha256


class ReferenceCompatibilityError(ValueError):

    pass


def validate_reference_metadata(
    metadata,
    predictor,
    model_hash
):

    if metadata["model"] != predictor.model_name:

        raise ReferenceCompatibilityError(
            "Reference model name mismatch"
        )

    if metadata["model_version"] != predictor.model_version:

        raise ReferenceCompatibilityError(
            "Reference model version mismatch"
        )

    if not math.isclose(

        metadata["threshold"],

        predictor.threshold,

        abs_tol=1e-12,

        rel_tol=0
    ):

        raise ReferenceCompatibilityError(
            "Reference threshold mismatch"
        )

    if metadata["model_sha256"] != model_hash:

        raise ReferenceCompatibilityError(
            "Reference model artifact hash mismatch"
        )


class ReferenceManager:

    def __init__(self, predictor):

        if not REFERENCE_PATH.exists():

            raise FileNotFoundError(
                "Monitoring reference artifact unavailable"
            )

        artifact = joblib.load(
            REFERENCE_PATH
        )

        self.data = artifact["data"]

        self.metadata = artifact["metadata"]

        if not isinstance(
            self.data,
            pd.DataFrame
        ):

            raise ValueError(
                "Invalid reference data format"
            )

        if self.data.empty:

            raise ValueError(
                "Reference dataset is empty"
            )

        if len(self.data) != self.metadata["sample_size"]:

            raise ValueError(
                "Reference sample size mismatch"
            )

        if not set(MONITORED_FEATURES).issubset(
            self.data.columns
        ):

            raise ValueError(
                "Reference features are incomplete"
            )

        self.model_hash = file_sha256(
            MODEL_PATH
        )

        validate_reference_metadata(

            self.metadata,

            predictor,

            self.model_hash
        )

    def get_data(self):

        return self.data.copy(deep=True)

    def get_metadata(self):

        return dict(self.metadata)

    def verify_model_file(self):

        current_hash = file_sha256(
            MODEL_PATH
        )

        if current_hash != self.model_hash:

            raise ReferenceCompatibilityError(
                "Model artifact changed after startup"
            )
