import requests

from dashboard.config import (
    API_BASE_URL,
    REQUEST_TIMEOUT
)


class APIError(Exception):
    pass


class FraudAPIClient:

    def __init__(
        self,
        base_url=API_BASE_URL
    ):

        self.base_url = base_url.rstrip("/")


    def _request(
        self,
        method,
        endpoint,
        payload=None,
        params=None
    ):

        url = self.base_url + endpoint

        try:

            response = requests.request(
                method=method,
                url=url,
                json=payload,
                params=params,
                timeout=REQUEST_TIMEOUT
            )

        except requests.exceptions.Timeout:

            raise APIError(
                "The API did not respond in time."
            ) from None

        except requests.exceptions.ConnectionError:

            raise APIError(
                "Unable to connect to the FastAPI server."
            ) from None

        except requests.exceptions.RequestException:

            raise APIError(
                "An API communication error occurred."
            ) from None

        if not response.ok:

            try:

                body = response.json()

                message = body.get(
                    "error",
                    body.get(
                        "detail",
                        "API request failed."
                    )
                )

            except ValueError:

                message = "API request failed."

            raise APIError(
                f"HTTP {response.status_code}: {message}"
            )

        try:

            return response.json()

        except ValueError:

            raise APIError(
                "The API returned an invalid response."
            ) from None


    def health(self):

        return self._request(
            "GET",
            "/health"
        )


    def model_info(self):

        return self._request(
            "GET",
            "/model/info"
        )


    def analytics_summary(self):

        return self._request(
            "GET",
            "/analytics/summary"
        )


    def predict(self, transaction):

        return self._request(
            "POST",
            "/predict",
            payload=transaction
        )


    def predict_batch(self, transactions):

        return self._request(
            "POST",
            "/predict/batch",
            payload={
                "transactions": transactions
            }
        )


    def transactions(
        self,
        limit=50,
        offset=0
    ):

        return self._request(
            "GET",
            "/transactions",
            params={
                "limit": limit,
                "offset": offset
            }
        )


    def transaction_detail(
        self,
        transaction_id
    ):

        return self._request(
            "GET",
            f"/transactions/{transaction_id}"
        )


    def predictions(
        self,
        limit=50,
        offset=0,
        is_fraud=None
    ):

        params = {
            "limit": limit,
            "offset": offset
        }

        if is_fraud is not None:

            params["is_fraud"] = is_fraud

        return self._request(
            "GET",
            "/predictions",
            params=params
        )


    def alerts(
        self,
        limit=50,
        offset=0,
        status=None
    ):

        params = {
            "limit": limit,
            "offset": offset
        }

        if status is not None:

            params["status"] = status

        return self._request(
            "GET",
            "/alerts",
            params=params
        )


    def update_alert(
        self,
        alert_id,
        status
    ):

        return self._request(
            "PATCH",
            f"/alerts/{alert_id}",
            payload={
                "status": status
            }
        )


    def investigation_queue(
        self,
        limit=25,
        offset=0,
        status=None,
        sort_by="highest_score"
    ):

        params = {
            "limit": limit,
            "offset": offset,
            "sort_by": sort_by
        }

        if status is not None:

            params["status"] = status

        return self._request(
            "GET",
            "/alerts/queue",
            params=params
        )


    def investigation_details(
        self,
        alert_id
    ):

        return self._request(
            "GET",
            f"/alerts/{alert_id}/details"
        )


    def explain(self, transaction):

        return self._request(
            "POST",
            "/explain",
            payload=transaction
        )


    def explain_alert(self, alert_id):

        return self._request(
            "GET",
            f"/explain/alert/{alert_id}"
        )


    def merchant_risk(self):

        return self._request(
            "GET",
            "/analytics/merchant-risk"
        )


    def channel_risk(self):

        return self._request(
            "GET",
            "/analytics/channel-risk"
        )


    def financial_exposure(self):

        return self._request(
            "GET",
            "/analytics/financial-exposure"
        )


    def temporal_risk(self):

        return self._request(
            "GET",
            "/analytics/temporal-risk"
        )


    def risk_segments(self):

        return self._request(
            "GET",
            "/analytics/risk-segments"
        )


    def global_shap(self, sample_size=100):

        return self._request(
            "GET",
            "/analytics/global-shap",
            params={
                "sample_size": sample_size
            }
        )


    def monitoring_health(self):

        return self._request(
            "GET",
            "/monitoring/health"
        )


    def monitoring_reference(self):

        return self._request(
            "GET",
            "/monitoring/reference"
        )


    def monitoring_drift(self, sample_size=1000):

        return self._request(
            "GET",
            "/monitoring/drift",
            params={
                "sample_size": sample_size
            }
        )
