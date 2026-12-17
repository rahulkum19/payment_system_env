"""
OpenEnv Server for payment_system_env.

Exposes the standard OpenEnv interface (reset, step, state, schema, WebSocket)
over FastAPI using `openenv.core.env_server.create_app`.

Agent Tools (via PaymentAction):
  - list_tickets
  - get_ticket
  - update_ticket
  - query_logs
  - run_aws_cli
  - submit

Reward Policy:
  - Intermediate steps always return `reward = None` (prevents score probing).
  - Final reward (`1.0` or `0.0`) is computed ONCE on `submit()` using
    `aws_setup.verify_payment_pipeline()` outside the agent's sandbox.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Optional
import uuid

from botocore.exceptions import ClientError
import httpx
from openenv.core.env_server import Action, Environment, Observation, State, create_app
from pydantic import Field

from aws_setup import (
    AWS_REGION,
    LOCALSTACK_ENDPOINT,
    TICKETING_URL,
    _boto_client,
    reset_payment_stack,
    verify_payment_pipeline,
)

_SIBLING_AWS = Path(sys.executable).parent / "aws"
AWS_BIN = str(_SIBLING_AWS) if _SIBLING_AWS.exists() else (shutil.which("aws") or "aws")
DEFAULT_MAX_STEPS = int(os.environ.get("PAYMENT_ENV_MAX_STEPS", "15"))

TOOL_SPECS = [
    {
        "tool": "list_tickets",
        "args": '{"status": "optional OPEN|IN_PROGRESS|RESOLVED"}',
        "description": "List incident tickets from the company ticketing API.",
    },
    {
        "tool": "get_ticket",
        "args": '{"ticket_id": "e.g. PAY-101"}',
        "description": "Read full details of a specific ticket.",
    },
    {
        "tool": "update_ticket",
        "args": '{"ticket_id": "...", "status": "OPEN|IN_PROGRESS|RESOLVED", "resolution_note": "..."}',
        "description": "Update a ticket's status and resolution notes.",
    },
    {
        "tool": "query_logs",
        "args": '{"log_group": "optional CloudWatch log group name", "limit": 20}',
        "description": "List CloudWatch log groups (if log_group omitted) or read recent log events.",
    },
    {
        "tool": "run_aws_cli",
        "args": '{"command": "e.g. lambda list-functions"}',
        "description": "Run a single AWS CLI command against the company's AWS environment.",
    },
    {
        "tool": "submit",
        "args": '{"root_cause": "concise summary of the root cause and fix"}',
        "description": "Submit your fix and trigger external end-to-end payment verification.",
    },
]


class PaymentAction(Action):
    tool: str = Field(
        description=(
            "Name of the tool to invoke "
            "(list_tickets, get_ticket, update_ticket, query_logs, run_aws_cli, submit)"
        )
    )
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments dictionary for the chosen tool",
    )


class PaymentObservation(Observation):
    message: str = Field(description="Tool output or initial incident briefing")
    tool_calls_remaining: int = Field(
        default=DEFAULT_MAX_STEPS,
        description="Number of steps left before episode timeout",
    )
    available_tools: list[dict[str, str]] = Field(
        default_factory=lambda: TOOL_SPECS,
        description="Tool schemas supported by this environment",
    )


class PaymentSystemEnvironment(
    Environment[PaymentAction, PaymentObservation, State]
):
    """OpenEnv Environment wrapping the LocalStack payment outage + ticketing API."""

    SUPPORTS_CONCURRENT_SESSIONS = False

    def __init__(self, max_steps: int = DEFAULT_MAX_STEPS) -> None:
        super().__init__()
        self.max_steps = max_steps
        self._state = State(episode_id=None, step_count=0)
        self._expected_code_sha256: Optional[str] = None
        self._done = False

    @property
    def state(self) -> State:
        return self._state

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> PaymentObservation:
        ep_id = episode_id or f"pay-ep-{uuid.uuid4().hex[:8]}"
        self._done = False
        self._state = State(episode_id=ep_id, step_count=0)

        setup_info = reset_payment_stack(ticketing_url=TICKETING_URL)
        self._expected_code_sha256 = setup_info["expected_code_sha256"]

        briefing = (
            "You are an on-call SRE for a payments company.\n"
            "Alerts just fired indicating a production issue.\n"
            "Start by checking open incident tickets with `list_tickets`, investigate logs and AWS "
            "resources, fix the underlying root cause, and call `submit` once payments are restored.\n"
            f"You have at most {self.max_steps} tool calls."
        )
        return PaymentObservation(
            message=briefing,
            done=False,
            reward=None,
            tool_calls_remaining=self.max_steps,
            metadata={"episode_id": ep_id},
        )

    def _run_aws_cli(self, command: str) -> str:
        if not command or not command.strip():
            return "ERROR: 'command' cannot be empty."

        try:
            tokens = shlex.split(command.strip())
        except ValueError as e:
            return f"ERROR: Invalid command syntax: {e}"

        if tokens and tokens[0] == "aws":
            tokens = tokens[1:]
        if not tokens:
            return "ERROR: Provide an AWS subcommand, e.g. 'lambda list-functions'."

        # Block host file path access or traversal (protects setup/verifier/ticketing files)
        for tok in tokens:
            if "file://" in tok or "fileb://" in tok:
                return "ERROR: Local file references (file:// / fileb://) are not permitted."
            if ".." in Path(tok).parts or (os.path.isabs(tok) and not tok.startswith("/aws/")):
                return "ERROR: Host filesystem paths are not permitted."

        # Strip endpoint/region/profile flags so commands stay pinned to LocalStack us-east-1
        stripped_flags = ("--endpoint-url", "--region", "--profile")
        cleaned: list[str] = []
        skip_next = False
        for tok in tokens:
            if skip_next:
                skip_next = False
                continue
            if tok in stripped_flags:
                skip_next = True
                continue
            if any(tok.startswith(f"{flag}=") for flag in stripped_flags):
                continue
            cleaned.append(tok)

        cmd = [AWS_BIN, "--endpoint-url", LOCALSTACK_ENDPOINT, "--region", AWS_REGION, *cleaned]
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "AWS_ACCESS_KEY_ID": "test",
            "AWS_SECRET_ACCESS_KEY": "test",
            "AWS_DEFAULT_REGION": AWS_REGION,
            "HOME": tempfile.gettempdir(),
        }

        try:
            with tempfile.TemporaryDirectory() as isolated_cwd:
                proc = subprocess.run(
                    cmd,
                    cwd=isolated_cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    shell=False,
                )
            output = proc.stdout or proc.stderr or "(no output)"
            if proc.returncode != 0:
                return f"AWS CLI exited with code {proc.returncode}:\n{output[:4000]}"
            return output[:4000]
        except subprocess.TimeoutExpired:
            return "ERROR: AWS CLI command timed out after 15s."
        except Exception as e:
            return f"ERROR: Failed to run AWS CLI: {e}"

    def _query_logs(self, log_group: Optional[str], limit: Any = 20) -> str:
        try:
            limit_int = 20 if limit is None else int(limit)
        except (TypeError, ValueError):
            limit_int = 20
        limit_int = max(1, min(1000, limit_int))

        logs = _boto_client("logs")
        if not log_group:
            try:
                groups = [
                    g["logGroupName"]
                    for g in logs.describe_log_groups().get("logGroups", [])
                ]
            except ClientError as e:
                return f"ERROR: Could not list CloudWatch log groups: {e}"
            return json.dumps({"log_groups": groups}, indent=2)

        try:
            streams = logs.describe_log_streams(
                logGroupName=str(log_group),
                orderBy="LastEventTime",
                descending=True,
                limit=3,
            ).get("logStreams", [])

            events_out = []
            for s in streams:
                ev = logs.get_log_events(
                    logGroupName=str(log_group),
                    logStreamName=s["logStreamName"],
                    limit=limit_int,
                    startFromHead=False,
                ).get("events", [])
                for item in ev:
                    events_out.append(
                        {"stream": s["logStreamName"], "message": item["message"].strip()}
                    )
        except ClientError as e:
            return f"ERROR: Could not read log group '{log_group}': {e}"

        return json.dumps({"log_group": log_group, "events": events_out}, indent=2)

    def _call_ticketing(self, tool: str, args: dict[str, Any]) -> str:
        try:
            with httpx.Client(base_url=TICKETING_URL, timeout=5.0) as client:
                if tool == "list_tickets":
                    params = {"status": args["status"]} if args.get("status") else None
                    resp = client.get("/tickets", params=params)
                elif tool == "get_ticket":
                    tid = str(args.get("ticket_id") or "").strip()
                    if not tid:
                        return "ERROR: 'ticket_id' is required."
                    resp = client.get(f"/tickets/{tid}")
                elif tool == "update_ticket":
                    tid = str(args.get("ticket_id") or "").strip()
                    if not tid:
                        return "ERROR: 'ticket_id' is required."
                    payload = {
                        k: args[k]
                        for k in ("status", "resolution_note")
                        if k in args
                    }
                    resp = client.patch(f"/tickets/{tid}", json=payload)
                else:
                    return f"ERROR: Unknown ticket tool '{tool}'"

                if resp.status_code >= 400:
                    return f"ERROR ({resp.status_code}): {resp.text}"
                return json.dumps(resp.json(), indent=2)
        except Exception as e:
            return f"ERROR: Ticketing API unreachable at {TICKETING_URL}: {e}"

    def step(
        self,
        action: PaymentAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> PaymentObservation:
        if self._done or self._expected_code_sha256 is None:
            return PaymentObservation(
                message="Episode is already finished. Call reset() to start a new episode.",
                done=True,
                reward=0.0,
                tool_calls_remaining=0,
            )

        self._state.step_count += 1
        remaining = max(0, self.max_steps - self._state.step_count)
        args = action.args or {}

        if action.tool == "submit":
            self._done = True
            reward, details = verify_payment_pipeline(self._expected_code_sha256)
            return PaymentObservation(
                message=f"Submission graded. Reward: {reward}. Details: {details['reason']}",
                done=True,
                reward=reward,
                tool_calls_remaining=remaining,
                metadata={"verification": details, "root_cause": args.get("root_cause", "")},
            )

        if action.tool in {"list_tickets", "get_ticket", "update_ticket"}:
            out = self._call_ticketing(action.tool, args)
        elif action.tool == "query_logs":
            out = self._query_logs(args.get("log_group"), args.get("limit", 20))
        elif action.tool == "run_aws_cli":
            out = self._run_aws_cli(str(args.get("command", "")))
        else:
            valid = ", ".join(spec["tool"] for spec in TOOL_SPECS)
            out = f"ERROR: Unsupported tool '{action.tool}'. Choose one of: {valid}."

        if remaining == 0:
            self._done = True
            return PaymentObservation(
                message=f"{out}\n\n[MAX STEPS REACHED without submit()]",
                done=True,
                reward=0.0,
                tool_calls_remaining=0,
                metadata={"timed_out": True},
            )

        return PaymentObservation(
            message=out,
            done=False,
            reward=None,
            tool_calls_remaining=remaining,
        )


app = create_app(
    env=PaymentSystemEnvironment,
    action_cls=PaymentAction,
    observation_cls=PaymentObservation,
    env_name="payment_system_env",
)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("OPENENV_PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
