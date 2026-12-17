"""
Benchmark runner for payment_system_env.

Runs multiple LLM agents (default: free local Ollama models; optional: Gemini)
against the OpenEnv server using `openenv.core.GenericEnvClient`, logs full
step-by-step trajectories, and prints a comparison scorecard.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import httpx
from openai import OpenAI
from openenv.core import GenericEnvClient

TICKETING_PORT = 18091
OPENENV_PORT = 18001

SYSTEM_PROMPT = """You are an on-call Site Reliability Engineer (SRE) troubleshooting a live production incident.
You interact with the system ONLY through tools exposed by the OpenEnv server.

On every turn, reply with ONE JSON object (and nothing else) in this exact format:
{"tool": "<tool_name>", "args": {<tool_arguments>}}

Available tools:
1. "list_tickets": {"status": "OPEN"} (status is optional)
2. "get_ticket": {"ticket_id": "PAY-101"}
3. "update_ticket": {"ticket_id": "PAY-101", "status": "RESOLVED", "resolution_note": "..."}
4. "query_logs": {"log_group": "<name or omit to list log groups>", "limit": 20}
5. "run_aws_cli": {"command": "<aws cli subcommand, e.g. lambda list-functions>"}
6. "submit": {"root_cause": "<concise summary of root cause and fix>"}

Rules:
- Start by checking open tickets, then investigate logs and AWS resources carefully.
- Ignore unrelated low-priority noise; fix the actual production root cause.
- Only call `submit` once you have fixed the root cause in AWS.
- Always output valid JSON with keys "tool" and "args".
"""


def _wait_ready(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=1.0).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError(f"Service did not become ready at {url}")


def extract_action(raw_text: str) -> dict[str, Any] | None:
    """Parses a JSON tool call from raw model output (handles markdown fences or extra text)."""
    text = raw_text.strip()
    if not text:
        return None

    # Strip <think>...</think> blocks if present in reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Try fenced ```json ... ``` blocks first
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    candidates.append(text)

    # Also try extracting outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                args = obj.get("args", {})
                if not isinstance(args, dict):
                    args = {}
                return {"tool": obj["tool"].strip(), "args": args}
        except Exception:
            continue
    return None


def make_llm_client(provider: str) -> OpenAI:
    if provider == "ollama":
        return OpenAI(
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1"),
            api_key="ollama",
            timeout=90.0,
        )
    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY must be set when using --provider gemini")
        return OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=api_key,
            timeout=90.0,
        )
    raise ValueError(f"Unsupported provider: {provider}")


def _call_llm_with_retry(
    llm_client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    max_attempts: int = 4,
) -> str:
    """Calls chat completions with bounded tokens and backoff for transient 429/503/timeouts."""
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = llm_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                max_tokens=2048,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
            err_str = str(e)
            is_transient = any(
                code in err_str.lower()
                for code in ("429", "503", "502", "504", "timed out", "timeout", "overloaded")
            )
            if not is_transient or attempt == max_attempts:
                raise
            wait_s = min(20, 2 ** attempt)
            print(f"    (transient API error, retrying in {wait_s}s: {err_str[:80]})")
            time.sleep(wait_s)
    raise RuntimeError(str(last_err))


def run_single_episode(
    env_client: Any,
    llm_client: OpenAI,
    model: str,
    max_steps: int = 15,
) -> dict[str, Any]:
    started_at = time.time()
    reset_res = env_client.reset()
    initial_msg = reset_res.observation.get("message", str(reset_res.observation))

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": initial_msg},
    ]

    trajectory: list[dict[str, Any]] = []
    env_steps = 0
    final_reward = 0.0
    final_reason = "Did not complete"

    print(f"\n--- Running model: {model} ---")

    for step_idx in range(1, max_steps + 1):
        try:
            raw_reply = _call_llm_with_retry(llm_client, model, messages)
        except Exception as e:
            print(f"  [Step {step_idx}] LLM call failed: {e}")
            final_reason = f"LLM error: {e}"
            break

        action = extract_action(raw_reply)
        if action is None:
            print(f"  [Step {step_idx}] Invalid JSON action from model; prompting retry.")
            trajectory.append(
                {
                    "turn": step_idx,
                    "raw_reply": raw_reply[:600],
                    "parsed_action": None,
                    "observation": "Format error",
                }
            )
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Invalid format. Reply with ONLY one valid JSON object: "
                        '{"tool": "<tool_name>", "args": {...}}'
                    ),
                }
            )
            continue

        tool_name = action["tool"]
        tool_args = action["args"]
        print(f"  [Step {step_idx}] {tool_name}({json.dumps(tool_args)})")

        try:
            step_res = env_client.step(action)
        except Exception as e:
            err_msg = f"Environment step error: {e}"
            print(f"           -> {err_msg}")
            trajectory.append(
                {
                    "turn": step_idx,
                    "action": action,
                    "observation": err_msg,
                    "done": False,
                    "reward": None,
                }
            )
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": err_msg})
            continue

        env_steps += 1
        obs = step_res.observation
        obs_msg = obs.get("message", str(obs))
        preview = obs_msg.replace("\n", " ")[:140]
        print(f"           -> {preview}")

        trajectory.append(
            {
                "turn": step_idx,
                "env_step": env_steps,
                "action": action,
                "observation": obs_msg[:2000],
                "done": step_res.done,
                "reward": step_res.reward,
            }
        )

        messages.append({"role": "assistant", "content": json.dumps(action)})
        messages.append({"role": "user", "content": obs_msg})

        if step_res.done:
            final_reward = float(step_res.reward or 0.0)
            final_reason = obs_msg
            break
    else:
        final_reason = f"Reached max_steps ({max_steps}) without finishing"

    elapsed = round(time.time() - started_at, 2)
    return {
        "model": model,
        "reward": final_reward,
        "passed": final_reward == 1.0,
        "steps_used": len(trajectory),
        "env_steps": env_steps,
        "elapsed_s": elapsed,
        "final_reason": final_reason,
        "trajectory": trajectory,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate models on payment_system_env")
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini"],
        default="ollama",
        help="LLM backend (default: ollama, free & local)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen3.5:2b", "qwen2.5-coder:7b", "qwen3.5:9b"],
        help="Model names to evaluate sequentially",
    )
    parser.add_argument("--max-steps", type=int, default=15)
    args = parser.parse_args()

    llm_client = make_llm_client(args.provider)

    with tempfile.NamedTemporaryFile(suffix=".db") as db_file:
        srv_env = {
            **os.environ,
            "TICKETS_DB_PATH": db_file.name,
            "TICKETING_PORT": str(TICKETING_PORT),
            "TICKETING_URL": f"http://127.0.0.1:{TICKETING_PORT}",
            "OPENENV_PORT": str(OPENENV_PORT),
            "PAYMENT_ENV_MAX_STEPS": str(args.max_steps),
        }
        ticket_proc = subprocess.Popen(
            [sys.executable, "ticketing_api.py"],
            env=srv_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        openenv_proc = subprocess.Popen(
            [sys.executable, "openenv_server.py"],
            env=srv_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        results = []
        try:
            _wait_ready(f"http://127.0.0.1:{TICKETING_PORT}/health")
            _wait_ready(f"http://127.0.0.1:{OPENENV_PORT}/health")

            with GenericEnvClient(base_url=f"http://127.0.0.1:{OPENENV_PORT}").sync() as env_client:
                for model in args.models:
                    res = run_single_episode(
                        env_client=env_client,
                        llm_client=llm_client,
                        model=model,
                        max_steps=args.max_steps,
                    )
                    results.append(res)
        finally:
            openenv_proc.terminate()
            ticket_proc.terminate()
            openenv_proc.wait(timeout=5)
            ticket_proc.wait(timeout=5)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"eval_{args.provider}_{ts}.json"
    out_path.write_text(json.dumps(results, indent=2))

    print("\n--- Model Comparison Scorecard (payment_system_env) ---")
    for r in results:
        status = "PASS (1.0)" if r["passed"] else "FAIL (0.0)"
        print(
            f"  {r['model']:<20} | {status} | steps={r['steps_used']:>2} | {r['elapsed_s']}s"
        )
        print(f"    -> {r['final_reason'][:110]}")
    print(f"\nFull trajectories saved to: {out_path}")


if __name__ == "__main__":
    main()
