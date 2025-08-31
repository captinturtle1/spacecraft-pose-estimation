import os
import kfp
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def submit_kubeflow_run():
    """
    Submits a compiled Kubeflow pipeline using the KFP SDK client.
    Reads all configuration from environment variables.
    """
    try:
        host = os.environ["KUBEFLOW_ENDPOINT"]
        token = os.environ["KUBEFLOW_BEARER_TOKEN"]
        pipeline_file = os.environ["PIPELINE_FILE"]
        experiment_name = os.environ["EXPERIMENT_NAME"]
        run_name = os.environ["RUN_NAME"]
        image_tag = os.environ["IMAGE_TAG"]
        model_name = os.environ["MODEL_NAME"]
        namespace = os.environ["KUBEFLOW_NAMESPACE"]

        logging.info(f"Attempting to connect to Kubeflow at host: {host}")

        client = kfp.Client(host=host, existing_token=token)

        logging.info("KFP client initialized successfully.")
        logging.info(f"Attempting to create a run in experiment: '{experiment_name}'")

        arguments = {"image_name": image_tag, "model_name": model_name}

        run_info = client.create_run_from_pipeline_package(
            pipeline_file=pipeline_file,
            arguments=arguments,
            run_name=run_name,
            experiment_name=experiment_name,
            namespace=namespace,
        )

        logging.info("---")
        logging.info("SUCCESS: Pipeline run submitted.")
        logging.info(f"  Run ID: {run_info.run_id}")
        logging.info(f"  View the run at: {host}/#/runs/details/{run_info.run_id}")
        logging.info("---")

    except Exception as e:
        logging.error("---")
        logging.error(f"FAILED to submit Kubeflow pipeline run.")
        logging.error(f"Error: {e}")
        logging.error("---")
        raise


if __name__ == "__main__":
    submit_kubeflow_run()
