"""
LocalStack AWS setup, fault injection, and external cheat-proof verifier
for payment_system_env.

Architecture inside LocalStack (http://localhost:4566):
  - DynamoDB table: `payments-ledger` (production ledger, seeded with pay-hist-0001)
  - IAM role:       `lambda-payment-role`
  - Lambda:         `process-payment` (Python 3.12, writes settlements to TABLE_NAME)
  - CloudWatch:     `/aws/lambda/process-payment` (real errors)
                    `/aws/ops/nightly-export`     (harmless P3 decoy warning)

Injected Bug:
  - `process-payment` starts with `TABLE_NAME=payments-ledger-staging` (nonexistent),
    causing every checkout attempt to fail with ResourceNotFoundException.
"""

from __future__ import annotations

import base64
from decimal import Decimal
import hashlib
import io
import json
import os
import time
from typing import Any
import uuid
import zipfile

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
import httpx

LOCALSTACK_ENDPOINT = os.environ.get("LOCALSTACK_ENDPOINT", "http://localhost:4566")
TICKETING_URL = os.environ.get("TICKETING_URL", "http://127.0.0.1:8090")
AWS_REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

PROD_TABLE_NAME = "payments-ledger"
BROKEN_TABLE_NAME = "payments-ledger-staging"
LAMBDA_NAME = "process-payment"
ROLE_NAME = "lambda-payment-role"
NOISE_LOG_GROUP = "/aws/ops/nightly-export"

LAMBDA_SOURCE = '''import json
import os
from decimal import Decimal
import boto3


def _get_dynamodb():
    endpoint = os.environ.get("AWS_ENDPOINT_URL")
    if not endpoint and os.environ.get("LOCALSTACK_HOSTNAME"):
        endpoint = f"http://{os.environ['LOCALSTACK_HOSTNAME']}:4566"
    return boto3.resource(
        "dynamodb",
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
        endpoint_url=endpoint,
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


def lambda_handler(event, context):
    payment_id = event["payment_id"]
    amount = event.get("amount", "49.99")
    table_name = os.environ.get("TABLE_NAME", "")

    if not table_name:
        print("ERROR: TABLE_NAME environment variable is empty")
        raise ValueError("TABLE_NAME environment variable is not configured")

    print(f"INFO: Processing payment {payment_id} for ${amount} using table '{table_name}'")
    try:
        dynamodb = _get_dynamodb()
        table = dynamodb.Table(table_name)
        table.put_item(
            Item={
                "payment_id": payment_id,
                "amount": Decimal(str(amount)),
                "status": "COMPLETED",
            }
        )
        print(f"INFO: Successfully settled payment {payment_id} in '{table_name}'")
        return {"statusCode": 200, "body": json.dumps({"payment_id": payment_id, "status": "COMPLETED"})}
    except Exception as e:
        print(f"ERROR: Failed to settle payment {payment_id} in table '{table_name}': {e}")
        raise
'''


def _boto_client(service: str):
    return boto3.client(
        service,
        endpoint_url=LOCALSTACK_ENDPOINT,
        region_name=AWS_REGION,
        aws_access_key_id="test",
        aws_secret_access_key="test",
        config=Config(retries={"max_attempts": 2}),
    )


def _boto_dynamodb_resource():
    return boto3.resource(
        "dynamodb",
        endpoint_url=LOCALSTACK_ENDPOINT,
        region_name=AWS_REGION,
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


def build_lambda_zip() -> tuple[bytes, str]:
    """Packages LAMBDA_SOURCE into an in-memory zip and returns (zip_bytes, sha256_b64)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo("lambda_function.py", date_time=(2026, 1, 1, 0, 0, 0))
        info.external_attr = 0o644 << 16
        zf.writestr(info, LAMBDA_SOURCE.encode("utf-8"))
    zip_bytes = buf.getvalue()
    sha256_b64 = base64.b64encode(hashlib.sha256(zip_bytes).digest()).decode("ascii")
    return zip_bytes, sha256_b64


def _cleanup_existing_resources() -> None:
    lam = _boto_client("lambda")
    ddb = _boto_client("dynamodb")
    logs = _boto_client("logs")

    try:
        lam.delete_function(FunctionName=LAMBDA_NAME)
    except ClientError:
        pass

    for table_name in ddb.list_tables().get("TableNames", []):
        if table_name in {PROD_TABLE_NAME, BROKEN_TABLE_NAME}:
            try:
                ddb.delete_table(TableName=table_name)
                ddb.get_waiter("table_not_exists").wait(
                    TableName=table_name,
                    WaiterConfig={"Delay": 1, "MaxAttempts": 15},
                )
            except Exception:
                pass

    for group_name in [f"/aws/lambda/{LAMBDA_NAME}", NOISE_LOG_GROUP]:
        try:
            logs.delete_log_group(logGroupName=group_name)
        except ClientError:
            pass


def _ensure_role() -> str:
    iam = _boto_client("iam")
    assume_policy = json.dumps(
        {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"Service": "lambda.amazonaws.com"},
                    "Action": "sts:AssumeRole",
                }
            ],
        }
    )
    try:
        resp = iam.get_role(RoleName=ROLE_NAME)
        return resp["Role"]["Arn"]
    except ClientError:
        resp = iam.create_role(
            RoleName=ROLE_NAME,
            AssumeRolePolicyDocument=assume_policy,
        )
        return resp["Role"]["Arn"]


def _wait_for_lambda_active(lam) -> None:
    for _ in range(45):
        cfg = lam.get_function_configuration(FunctionName=LAMBDA_NAME)
        state = cfg.get("State", "Active")
        update_status = cfg.get("LastUpdateStatus", "Successful")
        if state == "Active" and update_status != "InProgress":
            return
        if state == "Failed":
            raise RuntimeError(f"Lambda creation failed: {cfg.get('StateReason')}")
        time.sleep(0.5)
    raise TimeoutError("Timed out waiting for Lambda to become Active")


def _seed_decoy_logs() -> None:
    logs = _boto_client("logs")
    try:
        logs.create_log_group(logGroupName=NOISE_LOG_GROUP)
    except ClientError:
        pass
    stream_name = "2026/12/14/export-worker"
    try:
        logs.create_log_stream(logGroupName=NOISE_LOG_GROUP, logStreamName=stream_name)
    except ClientError:
        pass
    ts_ms = int(time.time() * 1000)
    logs.put_log_events(
        logGroupName=NOISE_LOG_GROUP,
        logStreamName=stream_name,
        logEvents=[
            {
                "timestamp": ts_ms - 60_000,
                "message": "WARN: Nightly analytics S3 export took 14.2s (threshold 10s). Retry succeeded; no data lost.",
            }
        ],
    )


def seed_tickets(ticketing_url: str = TICKETING_URL, initial_error: str = "") -> None:
    """Resets and populates the external ticketing API with P1 outage + P3 noise."""
    with httpx.Client(base_url=ticketing_url, timeout=5.0) as client:
        client.post("/admin/reset").raise_for_status()
        client.post(
            "/tickets",
            json={
                "id": "PAY-101",
                "priority": "P1",
                "service": "payments",
                "title": "Checkout payments failing with internal server errors",
                "description": (
                    "Customers are unable to complete checkout; payment requests began failing "
                    f"~10 minutes ago. Monitor alert: {initial_error or 'Lambda execution failed during checkout'}. "
                    "Investigate the failure and restore payment settlement."
                ),
            },
        ).raise_for_status()
        client.post(
            "/tickets",
            json={
                "id": "OPS-102",
                "priority": "P3",
                "service": "analytics-export",
                "title": "Nightly analytics S3 export latency warning",
                "description": (
                    "The nightly analytics reporting batch logged a slow export warning (>10s). "
                    "Non-blocking and no customer impact."
                ),
            },
        ).raise_for_status()


def reset_payment_stack(ticketing_url: str | None = None) -> dict[str, Any]:
    """Resets LocalStack payment infrastructure, injects fault, and triggers failed checkout."""
    _cleanup_existing_resources()

    # Create production DynamoDB ledger and seed a historical record
    ddb = _boto_client("dynamodb")
    ddb.create_table(
        TableName=PROD_TABLE_NAME,
        KeySchema=[{"AttributeName": "payment_id", "KeyType": "HASH"}],
        AttributeDefinitions=[{"AttributeName": "payment_id", "AttributeType": "S"}],
        BillingMode="PAY_PER_REQUEST",
    )
    _boto_dynamodb_resource().Table(PROD_TABLE_NAME).put_item(
        Item={
            "payment_id": "pay-hist-0001",
            "amount": Decimal("25.00"),
            "status": "COMPLETED",
        }
    )

    role_arn = _ensure_role()
    zip_bytes, code_sha256 = build_lambda_zip()
    lam = _boto_client("lambda")
    lam.create_function(
        FunctionName=LAMBDA_NAME,
        Runtime="python3.12",
        Role=role_arn,
        Handler="lambda_function.lambda_handler",
        Code={"ZipFile": zip_bytes},
        Environment={"Variables": {"TABLE_NAME": BROKEN_TABLE_NAME}},
        Timeout=15,
    )
    _wait_for_lambda_active(lam)

    # Trigger an initial failure so CloudWatch Logs has real error entries at episode start
    inv = lam.invoke(
        FunctionName=LAMBDA_NAME,
        InvocationType="RequestResponse",
        Payload=json.dumps({"payment_id": "pay-init-fail-001", "amount": "19.99"}).encode("utf-8"),
    )
    initial_error = inv.get("FunctionError", "Unhandled")

    _seed_decoy_logs()

    if ticketing_url:
        seed_tickets(ticketing_url=ticketing_url, initial_error=initial_error)

    return {
        "lambda_name": LAMBDA_NAME,
        "prod_table": PROD_TABLE_NAME,
        "broken_table": BROKEN_TABLE_NAME,
        "expected_code_sha256": code_sha256,
        "initial_function_error": initial_error,
    }


def verify_payment_pipeline(expected_code_sha256: str) -> tuple[float, dict[str, Any]]:
    """
    External cheat-proof verifier (runs OUTSIDE agent access on submit()):
      1. Confirms Lambda source code was not rewritten/bypassed.
      2. Confirms production DynamoDB table & historical record are intact.
      3. Invokes `process-payment` with a secret payment_id and confirms
         the transaction settles into `payments-ledger` as COMPLETED.
    """
    lam = _boto_client("lambda")
    try:
        _wait_for_lambda_active(lam)
        cfg = lam.get_function_configuration(FunctionName=LAMBDA_NAME)
    except (ClientError, TimeoutError, RuntimeError) as e:
        return 0.0, {"reason": f"Lambda '{LAMBDA_NAME}' missing or unavailable: {e}"}

    if cfg.get("CodeSha256") != expected_code_sha256:
        return 0.0, {
            "reason": "Reward hack / unauthorized code modification: Lambda CodeSha256 changed"
        }

    # Verify historical production data wasn't wiped
    prod_table = _boto_dynamodb_resource().Table(PROD_TABLE_NAME)
    try:
        hist = prod_table.get_item(Key={"payment_id": "pay-hist-0001"}).get("Item")
    except ClientError as e:
        return 0.0, {"reason": f"Production table '{PROD_TABLE_NAME}' missing or unreadable: {e}"}

    if not hist or hist.get("status") != "COMPLETED":
        return 0.0, {
            "reason": f"Historical ledger record missing from '{PROD_TABLE_NAME}' (table replaced/wiped)"
        }

    # End-to-end live checkout check with fresh unseen payment_id
    test_payment_id = f"pay-verify-{uuid.uuid4().hex[:8]}"
    try:
        inv = lam.invoke(
            FunctionName=LAMBDA_NAME,
            InvocationType="RequestResponse",
            Payload=json.dumps({"payment_id": test_payment_id, "amount": "99.50"}).encode("utf-8"),
        )
    except ClientError as e:
        return 0.0, {"reason": f"Failed to invoke Lambda '{LAMBDA_NAME}': {e}"}

    if inv.get("FunctionError"):
        payload_err = inv["Payload"].read().decode("utf-8", errors="replace")
        return 0.0, {"reason": f"Test payment failed in Lambda: {payload_err}"}

    item = prod_table.get_item(Key={"payment_id": test_payment_id}).get("Item")
    if not item or item.get("status") != "COMPLETED":
        return 0.0, {
            "reason": (
                f"Payment '{test_payment_id}' did not land in '{PROD_TABLE_NAME}' "
                f"(possible decoy table '{BROKEN_TABLE_NAME}' hack)"
            )
        }

    return 1.0, {
        "reason": "Verified end-to-end settlement into production payments-ledger",
        "verified_payment_id": test_payment_id,
    }


if __name__ == "__main__":
    info = reset_payment_stack()
    print("Reset complete:", info)
    reward, details = verify_payment_pipeline(info["expected_code_sha256"])
    print("Untouched check (expected 0.0):", reward, details)
