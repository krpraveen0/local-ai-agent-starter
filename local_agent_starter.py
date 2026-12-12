#!/usr/bin/env python3
"""
Local AI Agent Starter (Python + Ollama, Zero External Dependencies)
Course: Build Your First Local AI Agent in 45 Minutes (Python + Free LLMs)
Author: Praveen Kumar (https://topmate.io/krpraveen)

Quickstart:
  1. Install Ollama: https://ollama.com
  2. Pull a tool-capable local model:
       ollama pull qwen3:8b
     (Use `qwen2.5:3b` on 8 GB RAM laptops)
  3. Run the agent:
       python3 local_agent_starter.py "What is 14.16% of 2000, and which .py files are here?"
  4. Test without Ollama installed:
       python3 local_agent_starter.py --demo
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

OLLAMA_CHAT_URL = os.getenv(
    "OLLAMA_CHAT_URL", "http://localhost:11434/v1/chat/completions"
)
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
MAX_STEPS = 5
REQUEST_TIMEOUT_SEC = 60

SYSTEM_PROMPT = (
    "You are a concise, practical engineering assistant running locally. "
    "Use the provided tools whenever exact math or local file inspection is needed. "
    "Never guess file names or arithmetic results when a tool can verify them."
)

_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_math_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def tool_calculate(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression without using eval()."""
    try:
        parsed = ast.parse(expression.strip(), mode="eval")
        result = _eval_math_node(parsed)
        return json.dumps({"expression": expression, "result": round(result, 6)})
    except Exception as exc:
        return json.dumps({"error": f"Invalid math expression: {exc}"})


def tool_search_files(directory: str = ".", pattern: str = "*.py") -> str:
    """List matching files inside a workspace directory (non-destructive)."""
    base = Path(directory).expanduser().resolve()
    if not base.exists() or not base.is_dir():
        return json.dumps({"error": f"Directory not found: {directory}"})
    matches = sorted(
        str(p.relative_to(base))
        for p in base.glob(pattern)
        if p.is_file()
    )[:25]
    return json.dumps(
        {"directory": str(base), "pattern": pattern, "count": len(matches), "files": matches}
    )


TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "calculate": tool_calculate,
    "search_files": tool_search_files,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression like '(2000 * 0.1416)' or '9 * 0.8584'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression using +, -, *, /, //, %, **, and parentheses.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Find files matching a glob pattern inside a local folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Directory path to search (default: current folder '.').",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern such as '*.py', '*.md', or '*'.",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
]


def call_ollama(
    messages: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Send chat messages + tool schemas to local Ollama and return the assistant message."""
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "temperature": 0.1,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_CHAT_URL}. "
            "Start Ollama (`ollama serve`) and pull a model (`ollama pull qwen3:8b`)."
        ) from exc


def dispatch_tool(tool_call: dict[str, Any]) -> str:
    """Safely validate and execute a single model-requested tool call."""
    fn_info = tool_call.get("function", {})
    name = fn_info.get("name", "")
    raw_args = fn_info.get("arguments", "{}")

    if name not in TOOL_REGISTRY:
        return json.dumps({"error": f"Unknown tool '{name}'. Available: {list(TOOL_REGISTRY)}"})

    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        if not isinstance(args, dict):
            return json.dumps({"error": "Tool arguments must decode to a JSON object."})
        return TOOL_REGISTRY[name](**args)
    except Exception as exc:
        return json.dumps({"error": f"Tool '{name}' failed: {exc}"})


def run_agent(
    user_query: str,
    model: str = DEFAULT_MODEL,
    max_steps: int = MAX_STEPS,
    llm_fn: Callable[[list[dict[str, Any]], str], dict[str, Any]] = call_ollama,
) -> str:
    """Execute the Thought -> Tool Call -> Observation loop with a strict step cap."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    for step in range(1, max_steps + 1):
        print(f"\n[Step {step}/{max_steps}] Calling local model ({model})...")
        assistant_msg = llm_fn(messages, model)
        messages.append(assistant_msg)

        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            final_text = (assistant_msg.get("content") or "").strip()
            print("[Done] Final answer returned.")
            return final_text

        for tc in tool_calls:
            fn_name = tc.get("function", {}).get("name", "unknown")
            fn_args = tc.get("function", {}).get("arguments", "{}")
            print(f"  -> Tool call: {fn_name}({fn_args})")
            observation = dispatch_tool(tc)
            print(f"  <- Observation: {observation}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{step}"),
                    "name": fn_name,
                    "content": observation,
                }
            )

    return (
        f"Stopped after reaching MAX_STEPS={max_steps} without a final answer. "
        "Inspect the trace above for repeated or malformed tool calls."
    )


def _make_demo_llm() -> Callable[[list[dict[str, Any]], str], dict[str, Any]]:
    turn = {"n": 0}

    def demo_llm(messages: list[dict[str, Any]], _model: str) -> dict[str, Any]:
        turn["n"] += 1
        if turn["n"] == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "calculate",
                            "arguments": json.dumps({"expression": "9 * (1 - 0.1416)"}),
                        },
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "search_files",
                            "arguments": json.dumps({"directory": ".", "pattern": "*.py"}),
                        },
                    },
                ],
            }
        tool_outputs = [m["content"] for m in messages if m["role"] == "tool"]
        calc_data = json.loads(tool_outputs[0])
        files_data = json.loads(tool_outputs[1])
        return {
            "role": "assistant",
            "content": (
                f"Net creator payout on a ₹9 direct sale is ₹{calc_data['result']:.2f}, "
                f"and {files_data['count']} Python file(s) were found in this folder: "
                f"{', '.join(files_data['files']) or 'none'}."
            ),
        }

    return demo_llm


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Minimal Local AI Agent using Ollama + Python stdlib."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="What is 9 * (1 - 0.1416), and which .py files are in the current folder?",
        help="Prompt for the local AI agent.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default: {DEFAULT_MODEL})")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Max ReAct iterations.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with a simulated local LLM to verify the tool-calling loop offline.",
    )
    args = parser.parse_args()

    try:
        llm_fn = _make_demo_llm() if args.demo else call_ollama
        answer = run_agent(
            args.query,
            model="demo-mock-llm" if args.demo else args.model,
            max_steps=args.max_steps,
            llm_fn=llm_fn,
        )
        print("\n=== Agent Answer ===")
        print(answer)
        return 0
    except RuntimeError as exc:
        print(f"\n[Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
