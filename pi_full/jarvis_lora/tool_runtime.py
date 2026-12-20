"""Constrained tool dispatcher for a JARVIS-connected model.

No tool executes until the host explicitly registers a callback. The model cannot
supply Python code, shell commands, module names, or arbitrary URLs as executables.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

try:
    from jsonschema import validate
except ImportError as exc:  # fail closed
    raise RuntimeError("Install jsonschema to use JARVIS tool dispatch.") from exc


class ToolDispatcher:
    def __init__(self, catalog_path: str | Path | None = None):
        path = Path(catalog_path) if catalog_path else Path(__file__).with_name("tools.json")
        catalog = json.loads(path.read_text(encoding="utf-8"))
        self.specs = {item["name"]: item for item in catalog.get("tools", [])}
        self.executors: dict[str, Callable[..., Any]] = {}

    def register(self, name: str, callback: Callable[..., Any]) -> None:
        if name not in self.specs:
            raise KeyError(f"Tool is not in the approved catalog: {name}")
        if not callable(callback):
            raise TypeError("Tool executor must be callable")
        self.executors[name] = callback

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {"type": "function", "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            }}
            for spec in self.specs.values()
        ]

    def dispatch(self, name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
        if name not in self.specs:
            return {"ok": False, "error": "unknown_tool"}
        callback = self.executors.get(name)
        if callback is None:
            return {"ok": False, "error": "tool_not_connected"}
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else arguments
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            validate(instance=args, schema=self.specs[name]["parameters"])
            result = callback(**args)
            return {"ok": True, "tool": name, "result": result}
        except Exception as exc:
            return {"ok": False, "tool": name, "error": str(exc)[:500]}

    def dispatch_message(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """Dispatch OpenAI-compatible assistant tool_calls; host controls follow-up."""
        results = []
        for call in message.get("tool_calls", []):
            fn = call.get("function", {})
            results.append({
                "tool_call_id": call.get("id"),
                **self.dispatch(fn.get("name", ""), fn.get("arguments", "{}")),
            })
        return results
