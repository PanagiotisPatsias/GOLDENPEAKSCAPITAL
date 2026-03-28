"""
azure data explorer ingestion — pushes optimization results and telemetry to ADX.

in production this runs as the final stage of the azure pipeline,
after main.py generates report.json.

requires:
  pip install azure-kusto-data azure-kusto-ingest azure-storage-blob azure-identity
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

ADX_CLUSTER = os.environ.get("ADX_CLUSTER_URI", "https://baseload-adx.westeurope.kusto.windows.net")
ADX_DATABASE = os.environ.get("ADX_DATABASE", "energy_analytics")
BLOB_ACCOUNT = os.environ.get("BLOB_ACCOUNT", "baseloaddata")
BLOB_CONTAINER_RAW = "raw-telemetry"
BLOB_CONTAINER_RESULTS = "optimization-results"


def upload_data_to_blob(solar_path: Path, wind_path: Path) -> None:
    """upload raw telemetry files to azure blob storage."""
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient

    credential = DefaultAzureCredential()
    client = BlobServiceClient(
        account_url=f"https://{BLOB_ACCOUNT}.blob.core.windows.net",
        credential=credential,
    )
    container = client.get_container_client(BLOB_CONTAINER_RAW)

    for path in [solar_path, wind_path]:
        blob = container.get_blob_client(path.name)
        with open(path, "rb") as f:
            blob.upload_blob(f, overwrite=True)
        log.info("uploaded %s to blob storage", path.name)


def ingest_results_to_adx(report_path: Path) -> None:
    """push optimization results from report.json into ADX tables."""
    from azure.identity import DefaultAzureCredential
    from azure.kusto.data import KustoClient, KustoConnectionStringBuilder

    credential = DefaultAzureCredential()
    kcsb = KustoConnectionStringBuilder.with_azure_token_credential(
        ADX_CLUSTER, credential,
    )
    client = KustoClient(kcsb)

    report = json.loads(report_path.read_text())
    now = datetime.utcnow().isoformat()

    # ingest optimization results
    opt = report["optimal_mix"]
    client.execute(ADX_DATABASE, f"""
        .ingest inline into table OptimizationResults <|
        {now},{opt['solar_fraction']},{opt['wind_fraction']},{opt['solar_mw']},{opt['wind_mw']},{opt['baseload_mw']},{opt['curtailment_pct']},{opt['delivery_ratio']},{opt['cv']},10.0
    """)
    log.info("ingested optimization results to ADX")

    # ingest data quality
    dq = report["data_quality"]
    corr = report["correlation"]
    client.execute(ADX_DATABASE, f"""
        .ingest inline into table DataQuality <|
        {now},{dq['solar_hours']},{dq['wind_hours']},{dq['solar_cf']},{dq['wind_cf']},{dq['solar_negative_values_clamped']},{dq['wind_nan_values_interpolated']},{corr['pearson_r']},{corr['is_significant']}
    """)
    log.info("ingested data quality report to ADX")


def ingest_telemetry_to_adx(
    solar_path: Path, wind_path: Path,
) -> None:
    """push hourly telemetry into ADX HourlyTelemetry table.

    in production this would use kusto streaming ingestion or
    queued ingestion via azure.kusto.ingest for millions of rows.
    """
    from azure.identity import DefaultAzureCredential
    from azure.kusto.data import KustoConnectionStringBuilder
    from azure.kusto.data.data_format import DataFormat
    from azure.kusto.ingest import (
        QueuedIngestClient,
        IngestionProperties,
    )

    credential = DefaultAzureCredential()
    kcsb = KustoConnectionStringBuilder.with_azure_token_credential(
        ADX_CLUSTER.replace("https://", "https://ingest-"),
        credential,
    )
    ingest_client = QueuedIngestClient(kcsb)

    # solar telemetry
    props = IngestionProperties(
        database=ADX_DATABASE,
        table="HourlyTelemetry",
        data_format=DataFormat.CSV,
    )
    ingest_client.ingest_from_file(str(solar_path), ingestion_properties=props)
    log.info("queued solar telemetry for ADX ingestion")

    # wind telemetry
    ingest_client.ingest_from_file(str(wind_path), ingestion_properties=props)
    log.info("queued wind telemetry for ADX ingestion")


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Ingest data to Azure (Blob + ADX)")
    parser.add_argument("--solar", type=Path, required=True)
    parser.add_argument("--wind", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("output/report.json"))
    parser.add_argument("--skip-telemetry", action="store_true",
                        help="skip raw telemetry ingestion, only push results")
    args = parser.parse_args()

    upload_data_to_blob(args.solar, args.wind)
    ingest_results_to_adx(args.report)
    if not args.skip_telemetry:
        ingest_telemetry_to_adx(args.solar, args.wind)
