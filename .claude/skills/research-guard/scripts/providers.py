"""Run independent, noninteractive CLI reviewers against an explicit packet."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path


DEFAULT_AGY_MODEL = "gemini-4-neon-medium"


def check_text_integrity(text: str) -> str | None:
    """Return a short reason if text shows binary corruption or runaway token degeneration."""
    if "\x00" in text:
        return "nul byte in text"
    replacements = text.count("\ufffd")
    if replacements >= 5 or (len(text) >= 20 and replacements / len(text) > 0.02):
        return "corrupted UTF-8 replacement characters"
    controls = sum(1 for ch in text if ord(ch) < 32 and ch not in "\t\n\r")
    if controls >= 3:
        return "unexpected control characters in text"
    for token in text.split():
        if len(token) >= 200 and not re.fullmatch(r"[-=_#*~+|:.\\/]+", token):
            if re.search(r"([A-Za-z0-9\u0080-\uffff]{1,12})\1{24,}", token):
                return "runaway repeated token characters"
    words = re.findall(r"[A-Za-z0-9_]+", text)
    if len(words) >= 20:
        for width in range(1, 7):
            limit = len(words) - width * 20 + 1
            i = 0
            while i < limit:
                gram = tuple(w.lower() for w in words[i:i + width])
                if any(any(ch.isalpha() for ch in w) for w in gram):
                    repeats = 1
                    cursor = i + width
                    while cursor + width <= len(words):
                        nxt = tuple(w.lower() for w in words[cursor:cursor + width])
                        if nxt != gram:
                            break
                        repeats += 1
                        cursor += width
                    if repeats >= 20:
                        return "runaway repetitive token loop"
                    i = cursor
                else:
                    i += 1
    alpha_words = [w.lower() for w in words if any(ch.isalpha() for ch in w)]
    if len(alpha_words) >= 160 and len(set(alpha_words[-120:])) <= 3:
        return "collapsed vocabulary in output tail"
    return None


def _codex_command(model, final_file, research):
    command = ["codex", "-a", "never"]
    if research:
        command.append("--search")
    command.extend([
        "exec", "--sandbox", "read-only", "--ignore-user-config", "--ignore-rules",
        "--ephemeral", "--skip-git-repo-check", "--json", "-c", 'model_provider="openai"',
        "-c", 'forced_login_method="chatgpt"',
    ])
    for feature in ("plugins", "hooks", "apps", "shell_tool", "view_image"):
        command.extend(["--disable", feature])
    if not research:
        command.extend(["-c", 'web_search="disabled"'])
    if model:
        command.extend(["--model", model])
    return command + ["--output-last-message", str(final_file), "-"]


def _agy_command(model, timeout):
    settings = {
        "toolPermission": "strict",
        "agentMode": "",
        "allowNonWorkspaceAccess": False,
        "modelProvider": "",
        "useG1Credits": False,
    }
    return [
        "agy", "--model", model, "--input-format", "stream-json",
        "--output-format", "stream-json", "--disable-slash-commands", "--sandbox",
        "--settings", json.dumps(settings), "--print-timeout", f"{timeout}s",
    ]


def _events(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.isspace():
                continue
            try:
                event = json.loads(line)
            except ValueError as error:
                raise ValueError(f"Invalid JSON on stdout line {line_number}") from error
            if not isinstance(event, dict):
                raise ValueError(f"Expected an event on stdout line {line_number}")
            yield event


def _agy_response(stdout_file, model):
    initialized = False
    response = None
    for event in _events(stdout_file):
        if event.get("event") == "init":
            init = event.get("init")
            if initialized or not isinstance(init, dict):
                raise ValueError("Invalid Antigravity initialization event")
            if init.get("model") != model or init.get("permission_mode") != "strict":
                raise ValueError("Antigravity did not confirm the selected model and strict permissions")
            initialized = True
        if event.get("event") == "result":
            if not initialized or response is not None:
                raise ValueError("Unexpected Antigravity result event")
            result = event.get("result")
            if not isinstance(result, dict) or result.get("status") != "SUCCESS":
                raise ValueError("Antigravity did not report SUCCESS")
            response = result.get("response")
            if not isinstance(response, str) or not response.strip():
                if result.get("denied_actions"):
                    raise ValueError("Antigravity returned no final answer after a tool request was denied")
                raise ValueError("Antigravity returned an empty final response")
    if response is None:
        raise ValueError("Antigravity did not return a final result")
    return response


def _codex_response(stdout_file, final_file):
    completed = 0
    for event in _events(stdout_file):
        if event.get("type") in ("turn.failed", "error"):
            raise ValueError("Codex emitted an error during the review")
        if event.get("type") == "turn.completed":
            completed += 1
    if completed != 1:
        raise ValueError("Expected one completed Codex turn")
    if not final_file.is_file():
        raise ValueError("Codex did not write its final message")
    response = final_file.read_bytes().decode("utf-8")
    if not response.strip():
        raise ValueError("Codex returned an empty final response")
    return response


def _stop_process(process):
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        process.kill()
    process.wait()


def run_provider(provider: str, model: str | None, prompt: str, output_dir: Path,
                 timeout: int, research: bool = False) -> dict:
    """Write raw CLI streams and a verified response to a fresh provider directory."""
    if provider not in ("codex", "agy"):
        raise ValueError(f"Unknown provider: {provider}")
    if timeout <= 0:
        raise ValueError("Timeout must be positive")
    if provider == "agy":
        model = model or DEFAULT_AGY_MODEL
    started = time.monotonic()
    metadata = {"provider": provider, "model": model, "status": "error", "exit_code": None}
    output_dir = Path(output_dir).resolve()
    stdout_file = output_dir / "stdout.jsonl"
    stderr_file = output_dir / "stderr.log"
    # Keep CLI authentication in the installed client's normal store. An inherited
    # API key should not silently replace the user's interactive login.
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env.pop(key, None)

    with tempfile.TemporaryDirectory(prefix="research-guard-") as temporary:
        workspace = Path(temporary) / "workspace"
        workspace.mkdir()
        # Codex itself exports the final message. Keep it outside its working folder.
        final_file = Path(temporary) / "last-message"
        if provider == "agy":
            command = _agy_command(model, timeout)
            data = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
        else:
            command = _codex_command(model, final_file, research)
            data = prompt
        try:
            with stdout_file.open("xb") as stdout, stderr_file.open("xb") as stderr:
                process = subprocess.Popen(
                    command, cwd=workspace, env=env, stdin=subprocess.PIPE,
                    stdout=stdout, stderr=stderr, start_new_session=os.name == "posix",
                )
                try:
                    process.communicate(data.encode("utf-8"), timeout=timeout)
                except BaseException:
                    _stop_process(process)
                    raise
                finally:
                    metadata["exit_code"] = process.returncode
            if process.returncode:
                raise ValueError(f"{provider} exited with status {process.returncode}")
            if provider == "agy":
                response = _agy_response(stdout_file, model)
            else:
                response = _codex_response(stdout_file, final_file)
            integrity_error = check_text_integrity(response)
            if integrity_error is not None:
                raise ValueError(f"{provider} returned degenerated output: {integrity_error}")
            (output_dir / "response.md").write_bytes(response.encode("utf-8"))
            metadata["status"] = "ok"
        except FileNotFoundError as error:
            metadata["error"] = f"Missing executable or file: {error.filename}"
        except subprocess.TimeoutExpired:
            metadata["error"] = f"{provider} timed out after {timeout} seconds"
        except (ValueError, OSError) as error:
            metadata["error"] = str(error)
    metadata["duration_seconds"] = round(time.monotonic() - started, 3)
    return metadata
