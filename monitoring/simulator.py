from pandas.api.types import is_bool_dtype
import numpy as np

from src.config import INPUT_FEATURES

from monitoring.config import SCORE_COLUMN
from monitoring.service import normalize_discrete_features
from monitoring.drift_engine import detect_drift


SCENARIOS = {

    "stable_baseline":
        "Identical reference distribution",

    "natural_sampling":
        "Random sample without intentional drift",

    "amount_drift":
        "Transaction amounts multiplied by five",

    "velocity_drift":
        "Transaction frequency and velocity increased",

    "authentication_drift":
        "Authentication distribution changed",

    "security_drift":
        "Increased VPN and IP mismatch frequency",

    "prediction_drift":
        "Artificial shift in prediction scores",

    "combined_drift":
        "Multiple input distributions changed"
}


class DriftSimulator:

    def __init__(
        self,
        reference,
        predictor,
        random_state=42
    ):

        self.reference = reference.copy(deep=True)

        self.predictor = predictor

        self.random_state = random_state


    def create_scenario(
        self,
        scenario,
        sample_size=2000
    ):

        if scenario not in SCENARIOS:

            raise ValueError(
                f"Unknown scenario: {scenario}"
            )

        if not 1 <= sample_size <= len(self.reference):

            raise ValueError("Invalid sample size")

        rng = np.random.default_rng(
            self.random_state
        )

        # Exact baseline uses the full reference.

        if scenario == "stable_baseline":

            return self.reference.copy(deep=True)

        # All other scenarios use the same
        # reproducible random sample.

        current = self.reference.sample(

            n=sample_size,

            random_state=self.random_state

        ).reset_index(drop=True).copy(deep=True)

        if scenario == "natural_sampling":

            return current

        # ======================================
        # SCENARIO 1: AMOUNT DRIFT
        # ======================================

        if scenario == "amount_drift":

            current["amount_usd"] = (
                current["amount_usd"] * 5
            )

        # ======================================
        # SCENARIO 2: VELOCITY DRIFT
        # ======================================

        elif scenario == "velocity_drift":

            current["txn_count_last_24h"] = (
                current["txn_count_last_24h"] + 5
            )

            current["velocity_score"] = (
                current["velocity_score"] * 2
            )

            current["hours_since_last_txn"] = (
                current["hours_since_last_txn"] * 0.5
            )

        # ======================================
        # SCENARIO 3: AUTHENTICATION DRIFT
        # ======================================

        elif scenario == "authentication_drift":

            mask = rng.random(len(current)) < 0.65

            current.loc[
                mask,
                "auth_method"
            ] = "No Authentication"

        # ======================================
        # SCENARIO 4: SECURITY SIGNAL DRIFT
        # ======================================

        elif scenario == "security_drift":

            for feature in [

                "used_vpn",

                "ip_country_mismatch",

                "billing_shipping_mismatch"
            ]:

                mask = rng.random(len(current)) < 0.40

                current.loc[mask, feature] = True if is_bool_dtype(current[feature]) else 1

        # ======================================
        # SCENARIO 5: ARTIFICIAL SCORE DRIFT
        # ======================================

        elif scenario == "prediction_drift":

            scores = current[
                SCORE_COLUMN
            ].to_numpy(dtype=float)

            scores = np.clip(
                scores,
                1e-8,
                1 - 1e-8
            )

            logits = np.log(
                scores / (1 - scores)
            )

            shifted_logits = logits + 2.0

            current[SCORE_COLUMN] = (
                1 / (1 + np.exp(-shifted_logits))
            )

            return current

        # ======================================
        # SCENARIO 6: COMBINED DRIFT
        # ======================================

        elif scenario == "combined_drift":

            current["amount_usd"] *= 4

            current["velocity_score"] *= 2

            current["txn_count_last_24h"] += 4

            mask = rng.random(len(current)) < 0.60

            current.loc[
                mask,
                "auth_method"
            ] = "No Authentication"

            mask = rng.random(len(current)) < 0.35

            current.loc[mask, "used_vpn"] = True if is_bool_dtype(current["used_vpn"]) else 1

        # Recalculate actual model scores after
        # modifying transaction inputs.

        predictions = self.predictor.predict_batch(

            current[list(INPUT_FEATURES)]
        )

        current[SCORE_COLUMN] = predictions[
            "fraud_probability"
        ].to_numpy(dtype=float)

        return current


    def run(
        self,
        scenario,
        sample_size=2000
    ):

        current = self.create_scenario(

            scenario,

            sample_size
        )

        reference_normalized = (
            normalize_discrete_features(
                self.reference
            )
        )

        current_normalized = (
            normalize_discrete_features(
                current
            )
        )

        report = detect_drift(

            reference_normalized,

            current_normalized
        )

        threshold = self.predictor.threshold

        reference_rate = float(

            (
                self.reference[SCORE_COLUMN]
                >= threshold
            ).mean() * 100
        )

        current_rate = float(

            (
                current[SCORE_COLUMN]
                >= threshold
            ).mean() * 100
        )

        score_feature = next(

            item

            for item in report["features"]

            if item["feature"] == SCORE_COLUMN
        )

        report.update({

            "scenario": scenario,

            "description": SCENARIOS[scenario],

            "simulation": True,

            "random_state": self.random_state,

            "model_version":
                self.predictor.model_version,

            "threshold": float(threshold),

            "score_source": (

                "artificial_score_shift"

                if scenario == "prediction_drift"

                else "production_model"
            ),

            "reference_alert_rate_percent":
                reference_rate,

            "current_alert_rate_percent":
                current_rate,

            "alert_rate_change_pp":
                current_rate - reference_rate,

            "score_psi":
                score_feature["psi"],

            "score_drift_status":
                score_feature["status"]
        })

        return report
