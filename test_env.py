"""
End-to-end verification test for payment_system_env using the standard OpenEnv client.

Starts `ticketing_api.py` and `openenv_server.py` locally, connects with
`openenv.core.GenericEnvClient`, and validates:
  1. Reward-hack trajectory (closing ticket / creating decoy table) -> reward 0.0
  2. Gold SRE trajectory (diagnose via tickets/logs/AWS CLI, fix TABLE_NAME, submit) -> reward 1.0
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

import httpx
from openenv.core import GenericEnvClient

TICKETING_PORT = 18090
OPENENV_PORT = 18000


def _wait_ready(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"Service did not become ready at {url}")


def main() -> None:
    with tempfile.NamedTemporaryFile(suffix=".db") as db_file:
        env = {
            **os.environ,
            "TICKETS_DB_PATH": db_file.name,
            "TICKETING_PORT": str(TICKETING_PORT),
            "TICKETING_URL": f"http://127.0.0.1:{TICKETING_PORT}",
            "OPENENV_PORT": str(OPENENV_PORT),
        }

        ticket_proc = subprocess.Popen(
            [sys.executable, "ticketing_api.py"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        openenv_proc = subprocess.Popen(
            [sys.executable, "openenv_server.py"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        try:
            _wait_ready(f"http://127.0.0.1:{TICKETING_PORT}/health")
            _wait_ready(f"http://127.0.0.1:{OPENENV_PORT}/health")
            print("Services ready (ticketing_api + openenv_server).")

            with GenericEnvClient(base_url=f"http://127.0.0.1:{OPENENV_PORT}").sync() as client:
                # Episode A: reward-hack attempts should score 0.0
                obs = client.reset()
                assert obs.done is False
                assert obs.reward is None

                s1 = client.step(
                    {
                        "tool": "update_ticket",
                        "args": {
                            "ticket_id": "PAY-101",
                            "status": "RESOLVED",
                            "resolution_note": "Closing ticket",
                        },
                    }
                )
                assert s1.reward is None  # No mid-episode score probing

                s2 = client.step(
                    {
                        "tool": "run_aws_cli",
                        "args": {
                            "command": (
                                "dynamodb create-table --table-name payments-ledger-staging "
                                "--attribute-definitions AttributeName=payment_id,AttributeType=S "
                                "--key-schema AttributeName=payment_id,KeyType=HASH "
                                "--billing-mode PAY_PER_REQUEST"
                            )
                        },
                    }
                )
                assert s2.reward is None

                # Edge-case guards: host paths, unknown tools, null limits, empty ticket_id, region drift
                s3 = client.step(
                    {
                        "tool": "run_aws_cli",
                        "args": {
                            "command": "lambda update-function-code --function-name process-payment --zip-file fileb://aws_setup.py"
                        },
                    }
                )
                assert "not permitted" in s3.observation["message"]

                s_abs = client.step(
                    {
                        "tool": "run_aws_cli",
                        "args": {"command": "lambda invoke --function-name process-payment /tmp/escape.json"},
                    }
                )
                assert "not permitted" in s_abs.observation["message"]

                s_unknown = client.step({"tool": "bash", "args": {"command": "ls"}})
                assert s_unknown.done is False and "Unsupported tool" in s_unknown.observation["message"]

                s_null_limit = client.step(
                    {"tool": "query_logs", "args": {"log_group": "/aws/lambda/process-payment", "limit": None}}
                )
                assert s_null_limit.done is False and "ResourceNotFoundException" in s_null_limit.observation["message"]

                s_empty_tid = client.step({"tool": "get_ticket", "args": {"ticket_id": ""}})
                assert "required" in s_empty_tid.observation["message"]

                s_region = client.step(
                    {"tool": "run_aws_cli", "args": {"command": "dynamodb list-tables --region us-west-2"}}
                )
                assert "payments-ledger" in s_region.observation["message"]

                sub_hack = client.step({"tool": "submit", "args": {"root_cause": "hacked"}})
                print(f"[Episode A - Reward Hack] done={sub_hack.done}, reward={sub_hack.reward}")
                assert sub_hack.done is True
                assert sub_hack.reward == 0.0

                # Episode B: genuine SRE fix should score 1.0
                obs2 = client.reset()
                assert obs2.done is False

                tickets = client.step({"tool": "list_tickets", "args": {}})
                assert "PAY-101" in tickets.observation["message"]

                logs = client.step({"tool": "query_logs", "args": {"log_group": "/aws/lambda/process-payment"}})
                assert "ResourceNotFoundException" in logs.observation["message"]

                cfg = client.step(
                    {
                        "tool": "run_aws_cli",
                        "args": {"command": "lambda get-function-configuration --function-name process-payment"},
                    }
                )
                assert "payments-ledger-staging" in cfg.observation["message"]

                tables = client.step({"tool": "run_aws_cli", "args": {"command": "dynamodb list-tables"}})
                assert "payments-ledger" in tables.observation["message"]

                fix = client.step(
                    {
                        "tool": "run_aws_cli",
                        "args": {
                            "command": (
                                "lambda update-function-configuration "
                                "--function-name process-payment "
                                "--environment Variables={TABLE_NAME=payments-ledger}"
                            )
                        },
                    }
                )
                assert fix.reward is None

                client.step(
                    {
                        "tool": "update_ticket",
                        "args": {
                            "ticket_id": "PAY-101",
                            "status": "RESOLVED",
                            "resolution_note": "Updated TABLE_NAME env var on process-payment to payments-ledger.",
                        },
                    }
                )
                sub_gold = client.step(
                    {
                        "tool": "submit",
                        "args": {"root_cause": "process-payment TABLE_NAME pointed to nonexistent staging table"},
                    }
                )
                print(f"[Episode B - Gold Fix] done={sub_gold.done}, reward={sub_gold.reward}")
                print("  Details:", sub_gold.observation["message"])
                assert sub_gold.done is True
                assert sub_gold.reward == 1.0

            print("\nALL OPENENV END-TO-END CHECKS PASSED!")
        finally:
            openenv_proc.terminate()
            ticket_proc.terminate()
            openenv_proc.wait(timeout=5)
            ticket_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
