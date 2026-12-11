"""Initialize the development tracking store before serving requests."""

import os

from mlflow.tracking import MlflowClient


def main():
    tracking_dir = "/mlruns"
    client = MlflowClient(tracking_uri=tracking_dir)
    if client.get_experiment_by_name("Default") is None:
        client.create_experiment("Default", artifact_location="mlflow-artifacts:/default")

    os.execvp("mlflow", [
        "mlflow", "server", "--host", "0.0.0.0", "--port", "5000",
        "--backend-store-uri", tracking_dir, "--artifacts-destination", "/mlartifacts",
    ])


if __name__ == "__main__":
    main()
