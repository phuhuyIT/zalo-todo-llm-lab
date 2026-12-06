"""Zero-shot eval through llama-server.

Qwen4-35B-A3B is a GGUF mixture-of-experts model. The Unsloth runner cannot load
it. This module starts one llama-server process, sends the same system prompt
and the scoped tool list used by the Unsloth eval, and scores the reply with
the same validator.

Thinking stays off. Qwen4 thinks by default, and a 384-token budget spent inside
``<think>`` never reaches the tool call. The n-gram table stays on the CPU
(``-ot per_layer_token_embd=CPU``) so an L4 can hold the experts.

Batch size stays 1. After UD-IQ4_XS loads, a Colab L4 has only a couple of
gigabytes free.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from src.adapters.base import ParsedToolCall, parse_tool_payload
from src.eval.run_eval import (
    _failed_case,
    _record_failure,
    _trace,
    _write_report,
    evaluate_prediction,
    load_cases,
    summarize,
)
from src.spec.prompt_builder import prompt_from_case
from src.spec.tools_schema import get_scoped_tools

_FUNCTION = re.compile(r"<function=([^>\n]+)>", re.IGNORECASE)
_PARAMETER = re.compile(
    r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL | re.IGNORECASE,
)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_INTEGER = re.compile(r"-?\d+")
_FLOAT = re.compile(r"-?\d+\.\d+")


@dataclass(frozen=True)
class LlamaCppSpec:
    key: str
    hf_repo: str
    context: int
    temperature: float
    max_new_tokens: int
    top_p: float
    top_k: int
    min_p: float
    reasoning: str
    gpu_layers: int
    parallel: int
    load_mode: str
    lazy_mode: str
    flash_attn: str
    override_tensors: tuple[str, ...]
    approx_vram_gb: float
    notes: str


@dataclass(frozen=True)
class Completion:
    text: str
    tool_calls: list[Any] | None = None


Completer = Callable[[list[dict[str, str]], list[dict[str, Any]]], Completion]


def _yaml_switch(value: Any, *, enabled: str, disabled: str) -> str:
    """PyYAML 1.1 reads bare ``on`` and ``off`` as booleans. Keep the llama.cpp spellings."""
    if isinstance(value, bool):
        return enabled if value else disabled
    return str(value)


def load_llama_registry(path: str | Path = "configs/llama_cpp.yaml") -> dict[str, LlamaCppSpec]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    shared = dict(raw.get("inference") or {})
    specs: dict[str, LlamaCppSpec] = {}
    for key, item in (raw.get("models") or {}).items():
        merged = {**shared, **(item or {})}
        tensors = merged.get("override_tensors") or []
        specs[key] = LlamaCppSpec(
            key=key,
            hf_repo=str(merged["hf_repo"]),
            context=int(merged.get("context", 4096)),
            temperature=float(merged.get("temperature", 0.0)),
            max_new_tokens=int(merged.get("max_new_tokens", 384)),
            top_p=float(merged.get("top_p", 1.0)),
            top_k=int(merged.get("top_k", 20)),
            min_p=float(merged.get("min_p", 0.0)),
            reasoning=_yaml_switch(merged.get("reasoning", "off"), enabled="on", disabled="off"),
            gpu_layers=int(merged.get("gpu_layers", 99)),
            parallel=int(merged.get("parallel", 1)),
            load_mode=str(merged.get("load_mode", "mmap")),
            lazy_mode=_yaml_switch(merged.get("lazy_mode", "on"), enabled="on", disabled="off"),
            flash_attn=_yaml_switch(merged.get("flash_attn", "on"), enabled="on", disabled="off"),
            override_tensors=tuple(str(tensor) for tensor in tensors),
            approx_vram_gb=float(merged.get("approx_vram_gb", 0)),
            notes=str(merged.get("notes") or ""),
        )
    return specs


def _flag_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value)


def server_argv(spec: LlamaCppSpec, *, binary: str, port: int) -> list[str]:
    """Flags for one resident llama-server. Parallel stays 1 so the context is not split."""
    if spec.parallel != 1:
        raise ValueError("llama.cpp eval keeps --parallel 1 so the full context is one slot")
    argv = [
        binary,
        "-hf",
        spec.hf_repo,
        "--alias",
        spec.key,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(spec.context),
        "--parallel",
        "1",
        "--n-gpu-layers",
        str(spec.gpu_layers),
        "--n-predict",
        str(spec.max_new_tokens),
        "--load-mode",
        spec.load_mode,
        "--lazy-mode",
        spec.lazy_mode,
        "--reasoning",
        spec.reasoning,
        "--jinja",
        "--temp",
        _flag_number(spec.temperature),
        "--top-p",
        _flag_number(spec.top_p),
        "--top-k",
        str(spec.top_k),
        "--min-p",
        _flag_number(spec.min_p),
        "--flash-attn",
        spec.flash_attn,
    ]
    for tensor in spec.override_tensors:
        argv.extend(["-ot", tensor])
    return argv


def case_request(case: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Lab prompt plus the same scoped OpenAI tool list the Unsloth runner passes in."""
    built = prompt_from_case(case)
    messages = [
        {"role": "system", "content": built.system},
        {"role": "user", "content": built.user},
    ]
    tools = get_scoped_tools(str(case.get("user_text") or ""))
    return messages, tools


def _coerce_parameter(raw: str) -> Any:
    text = raw.strip()
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if text in {"true", "false"}:
        return text == "true"
    if text == "null":
        return None
    if _INTEGER.fullmatch(text):
        return int(text)
    if _FLOAT.fullmatch(text):
        return float(text)
    return text


def parse_qwen4_xml(text: str) -> ParsedToolCall | None:
    """Read Qwen4's ``<function=name><parameter=key>value</parameter>`` tool call."""
    match = _FUNCTION.search(text)
    if match is None:
        return None
    name = match.group(1).strip()
    if name.startswith("functions."):
        name = name[len("functions.") :]
    rest = text[match.end() :]
    closing = rest.lower().find("</function>")
    body = rest if closing < 0 else rest[:closing]
    arguments: dict[str, Any] = {}
    for param in _PARAMETER.finditer(body):
        arguments[param.group(1).strip()] = _coerce_parameter(param.group(2))
    if not name:
        return None
    return ParsedToolCall(name=name, arguments=arguments)


def parse_openai_tool_calls(tool_calls: list[Any] | None) -> ParsedToolCall | None:
    if not tool_calls:
        return None
    first = tool_calls[0]
    if not isinstance(first, dict):
        return None
    function = first.get("function") if isinstance(first.get("function"), dict) else first
    if not isinstance(function, dict):
        return None
    name = function.get("name")
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        return None
    return ParsedToolCall(name=name, arguments=arguments)


def parse_llama_output(text: str, tool_calls: list[Any] | None = None) -> ParsedToolCall | None:
    structured = parse_openai_tool_calls(tool_calls)
    if structured is not None:
        return structured
    parsed = parse_tool_payload(text, prefer_tool_tag=True)
    if parsed is not None:
        return parsed
    return parse_qwen4_xml(_THINK.sub("", text))


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in {None, "text"}
        )
    text = content if isinstance(content, str) else ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if isinstance(reasoning, str) and reasoning.strip():
        return f"<think>{reasoning}</think>{text}"
    return text


def completion_from_response(payload: dict[str, Any]) -> Completion:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError("llama-server returned no choices")
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        raise RuntimeError("llama-server returned no message")
    tool_calls = message.get("tool_calls")
    text = _message_text(message)
    if tool_calls:
        extra = json.dumps(tool_calls, ensure_ascii=False)
        text = f"{text}\n{extra}".strip() if text else extra
    return Completion(text=text, tool_calls=tool_calls if isinstance(tool_calls, list) else None)


def chat_payload(spec: LlamaCppSpec, messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> dict[str, Any]:
    thinking = spec.reasoning != "off"
    template_kwargs: dict[str, Any] = {
        "enable_thinking": thinking,
        "preserve_thinking": False,
        "reasoning_effort": spec.reasoning,
    }
    return {
        "model": spec.key,
        "messages": messages,
        "tools": tools,
        "temperature": spec.temperature,
        "max_tokens": spec.max_new_tokens,
        "stream": False,
        "chat_template_kwargs": template_kwargs,
    }


def run_cases(
    spec: LlamaCppSpec,
    cases: list[dict[str, Any]],
    complete: Completer,
    *,
    peak_vram_gb: float | None = None,
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    latencies: list[float] = []
    for case in cases:
        messages, tools = case_request(case)
        started = time.perf_counter()
        try:
            completion = complete(messages, tools)
        except Exception as exc:
            _record_failure(details, latencies, case, exc)
            continue
        latencies.append(time.perf_counter() - started)
        parsed = parse_llama_output(completion.text, completion.tool_calls)
        scored = evaluate_prediction(
            case,
            None if parsed is None else parsed.name,
            None if parsed is None else parsed.arguments,
        )
        details.append(
            _trace(
                case,
                completion.text,
                None if parsed is None else parsed.name,
                None if parsed is None else parsed.arguments,
                scored,
            )
        )
    return summarize(spec.key, details, latencies, peak_vram_gb)


def gpu_memory_gb() -> float | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    values = [float(line.strip()) for line in output.splitlines() if line.strip().replace(".", "", 1).isdigit()]
    if not values:
        return None
    return max(values) / 1024.0


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"llama-server HTTP {exc.code}: {body[:500]}") from exc


def _health(base_url: str) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(base_url + path, timeout=2) as response:
                if 200 <= response.status < 300:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return False


class LlamaCppServer:
    """One llama-server process. The model stays loaded across the golden set."""

    def __init__(
        self,
        spec: LlamaCppSpec,
        *,
        binary: str,
        port: int,
        startup_timeout: float,
        request_timeout: float,
    ) -> None:
        self.spec = spec
        self.command = server_argv(spec, binary=binary, port=port)
        self.base_url = f"http://127.0.0.1:{port}"
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "LlamaCppServer":
        print(shlex.join(self.command), flush=True)
        try:
            self._proc = subprocess.Popen(
                self.command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
                bufsize=1,
            )
        except FileNotFoundError as exc:
            raise SystemExit(
                f"llama-server was not found at {self.command[0]}. "
                "Build llama.cpp from 4 December 2026 or later (Qwen4 support is pull request 33626) "
                "and pass --llama-server."
            ) from exc
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        self._wait_ready()
        return self

    def __exit__(self, *_exc: object) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            import os
            import signal

            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

    def complete(self, messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> Completion:
        payload = chat_payload(self.spec, messages, tools)
        body = _post_json(self.base_url + "/v1/chat/completions", payload, self.request_timeout)
        return completion_from_response(body)

    def _pump(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            print(line, end="", flush=True)

    def _wait_ready(self) -> None:
        proc = self._proc
        if proc is None:
            raise RuntimeError("llama-server was not started")
        deadline = time.monotonic() + self.startup_timeout
        announced = 0.0
        started = time.monotonic()
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with status {proc.returncode} before it was ready")
            if _health(self.base_url):
                return
            elapsed = time.monotonic() - started
            if elapsed - announced >= 30:
                announced = elapsed
                print(f"waiting for llama-server ({elapsed:.0f}s)", flush=True)
            time.sleep(2)
        raise TimeoutError(
            f"llama-server did not become ready within {self.startup_timeout:.0f}s. "
            "The first run also downloads the GGUF, about 32 GB for UD-IQ4_XS."
        )


def run_llama_models(
    model_keys: list[str],
    cases: list[dict[str, Any]],
    *,
    registry_path: str | Path = "configs/llama_cpp.yaml",
    binary: str = "llama-server",
    port: int = 8088,
    startup_timeout: float = 1800,
    request_timeout: float = 300,
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    registry = load_llama_registry(registry_path)
    rows: list[dict[str, Any]] = []
    for key in model_keys:
        if key not in registry:
            raise SystemExit(f"Unknown llama.cpp model {key}. Known: {', '.join(registry)}")
        spec = registry[key]
        try:
            with LlamaCppServer(
                spec,
                binary=binary,
                port=port,
                startup_timeout=startup_timeout,
                request_timeout=request_timeout,
            ) as server:
                peak = gpu_memory_gb()
                row = run_cases(spec, cases, server.complete, peak_vram_gb=peak)
                after = gpu_memory_gb()
                if after is not None and (peak is None or after > peak):
                    row["peak_vram_gb"] = after
            rows.append(row)
        except Exception as exc:
            print(f"{key}: model run failed: {exc}")
            rows.append(summarize(key, [_failed_case(str(exc))], [], None))
        if output_path is not None:
            _write_report(rows, output_path)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the golden set with llama-server. Built for Qwen4 on an L4.")
    parser.add_argument("--models", nargs="+", default=["qwen4-35b-a3b"])
    parser.add_argument("--golden", default="data/golden_eval.jsonl")
    parser.add_argument("--registry", default="configs/llama_cpp.yaml")
    parser.add_argument("--output", default="results/benchmark_qwen4.md")
    parser.add_argument("--llama-server", default="llama-server")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Must stay 1. UD-IQ4_XS already fills an L4.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the llama-server command and exit.")
    args = parser.parse_args(argv)
    if args.batch_size != 1:
        raise SystemExit("--batch-size must be 1 for the llama.cpp eval. The L4 has no room for a second prompt.")
    registry = load_llama_registry(args.registry)
    if args.dry_run:
        for key in args.models:
            if key not in registry:
                raise SystemExit(f"Unknown llama.cpp model {key}. Known: {', '.join(registry)}")
            print(shlex.join(server_argv(registry[key], binary=args.llama_server, port=args.port)))
        return 0
    cases = load_cases(args.golden)
    rows = run_llama_models(
        args.models,
        cases,
        registry_path=args.registry,
        binary=args.llama_server,
        port=args.port,
        startup_timeout=args.startup_timeout,
        request_timeout=args.request_timeout,
        output_path=args.output,
    )
    print(Path(args.output).read_text(encoding="utf-8"))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
