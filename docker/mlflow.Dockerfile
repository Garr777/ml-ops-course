FROM ghcr.io/mlflow/mlflow:v2.11.3
RUN pip install --no-cache-dir "psycopg2-binary>=2.9,<3.0" "boto3>=1.34,<2.0"
