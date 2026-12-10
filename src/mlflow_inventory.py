from mlflow import MlflowClient
from mlflow.entities import ViewType


def collect_pages(method, **kwargs):

    items = []

    token = None

    while True:

        page = method(
            **kwargs,
            page_token=token
        )

        items.extend(page)

        token = page.token

        if not token:
            break

    return items


def build_inventory(tracking_uri):

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri
    )

    experiments = collect_pages(
        client.search_experiments,
        view_type=ViewType.ALL,
        max_results=100
    )

    inventory = {
        "experiments": {},
        "runs": {},
        "registered_models": {},
        "model_versions": {}
    }

    for experiment in experiments:

        experiment_id = experiment.experiment_id

        inventory["experiments"][experiment_id] = {
            "name": experiment.name,
            "artifact_location":
                experiment.artifact_location,
            "lifecycle_stage":
                experiment.lifecycle_stage,
            "tags": dict(experiment.tags)
        }

        runs = collect_pages(
            client.search_runs,
            experiment_ids=[experiment_id],
            run_view_type=ViewType.ALL,
            max_results=100
        )

        for run in runs:

            info = run.info
            data = run.data

            metric_history = {}

            for key in data.metrics:

                history = client.get_metric_history(
                    info.run_id,
                    key
                )

                metric_history[key] = sorted(
                    [
                        {
                            "value": metric.value,
                            "step": metric.step,
                            "timestamp": metric.timestamp
                        }
                        for metric in history
                    ],
                    key=lambda item: (
                        item["step"],
                        item["timestamp"],
                        item["value"]
                    )
                )

            inventory["runs"][info.run_id] = {
                "experiment_id": info.experiment_id,
                "run_name": info.run_name,
                "status": info.status,
                "artifact_uri": info.artifact_uri,
                "lifecycle_stage":
                    info.lifecycle_stage,
                "metrics": dict(data.metrics),
                "parameters": dict(data.params),
                "tags": dict(data.tags),
                "metric_history": metric_history
            }

    models = collect_pages(
        client.search_registered_models,
        max_results=100
    )

    for model in models:

        inventory["registered_models"][model.name] = {
            "description": model.description,
            "tags": dict(model.tags),
            "aliases": dict(model.aliases)
        }

    versions = collect_pages(
        client.search_model_versions,
        max_results=100
    )

    for version in versions:

        key = f"{version.name}/{version.version}"

        inventory["model_versions"][key] = {
            "name": version.name,
            "version": str(version.version),
            "run_id": version.run_id,
            "source": version.source,
            "status": version.status,
            "description": version.description,
            "tags": dict(version.tags)
        }

    return inventory


def summarize_inventory(inventory):

    for key, records in inventory.items():

        print(f"{key:22s}: {len(records)}")
