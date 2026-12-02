"""A mocked kosa8 Cloud API for the unit tests, plugged into ``kosa8.AsyncCloud`` as its transport.

Commands really run on this machine through ``sh`` (the same wrapper scripts the package sends to
kosa8), and the files API reads and writes real paths, so tests point ``working_dir`` and ``run_dir``
at a temporary directory. Error answers copy what kosa8 Cloud sends (checked live): 404 for a
missing path, 400 "is a folder" for reading a directory, listing a file returns that file.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from kosa8 import AsyncCloud

API_KEY = "k8c_live_fakefakefakefakefake"
BASE_URL = "https://fake.kosa8.test"


@dataclass
class FakeSandbox:
    id: str
    state: str = "running"
    create_body: dict[str, Any] = field(default_factory=dict)

    def info(self) -> dict[str, Any]:
        return {"id": self.id, "state": self.state}


class FakeKosa8:
    def __init__(self, *, path_prefix: str | None = None) -> None:
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.calls: list[tuple[str, str]] = []
        self.exec_bodies: list[dict[str, Any]] = []
        self.max_file_bytes = 8 * 1024 * 1024
        self.faults: dict[tuple[str, str], list[tuple[int, str]]] = {}
        self._path_prefix = path_prefix
        self._procs: set[asyncio.subprocess.Process] = set()

    def cloud(self) -> AsyncCloud:
        return AsyncCloud(API_KEY, base_url=BASE_URL, async_opener=self.opener)

    def fail(self, method: str, suffix: str, status: int, code: str = "host_failed", times: int = 1) -> None:
        self.faults.setdefault((method, suffix), []).extend([(status, code)] * times)

    def count(self, method: str, suffix: str) -> int:
        return sum(1 for m, p in self.calls if m == method and p.endswith(suffix))

    async def reap(self) -> None:
        for proc in list(self._procs):
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

    @staticmethod
    def _json(status: int, body: Any) -> tuple[int, bytes, dict[str, str]]:
        return status, json.dumps(body).encode(), {"Content-Type": "application/json"}

    def _error(self, status: int, code: str, message: str = "") -> tuple[int, bytes, dict[str, str]]:
        return self._json(status, {"error": code, "message": message or code})

    async def opener(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> Any:
        parts = urlsplit(url)
        path, query = parts.path, parse_qs(parts.query)
        self.calls.append((method, path))
        for (fault_method, suffix), queue in self.faults.items():
            if fault_method == method and path.endswith(suffix) and queue:
                status, code = queue.pop(0)
                return self._error(status, code)
        return await self._route(method, path, query, headers, body)

    @staticmethod
    def _entry(p: Path) -> dict[str, Any]:
        st = p.lstat()
        kind = "dir" if p.is_dir() else ("symlink" if p.is_symlink() else "file")
        return {"name": p.name, "path": str(p), "type": kind, "size": 0 if kind == "dir" else st.st_size, "mode": st.st_mode & 0o777}

    async def _route(self, method: str, path: str, query: dict[str, list[str]], headers: dict[str, str], body: bytes | None) -> Any:
        if path == "/v1/sandboxes" and method == "POST":
            data = json.loads(body or b"{}")
            box = FakeSandbox(id=f"sbx_{uuid.uuid4().hex[:16]}", create_body=data)
            self.sandboxes[box.id] = box
            return self._json(201, {"sandbox": box.info()})
        m = re.fullmatch(r"/v1/sandboxes/([^/]+)(/.*)?", path)
        if not m:
            return self._error(404, "not_found", f"no route {path}")
        box = self.sandboxes.get(m.group(1))
        if box is None or box.state == "deleted":
            return self._error(404, "not_found", "no such sandbox")
        rest = m.group(2) or ""
        fp = (query.get("path") or [""])[0]
        target = Path(fp) if fp else None

        if rest == "" and method == "GET":
            return self._json(200, {"sandbox": box.info()})
        if rest == "" and method == "DELETE":
            box.state = "deleted"
            return self._json(200, {"deleted": True})
        if rest == "/sleep" and method == "POST":
            box.state = "sleeping"
            return self._json(200, {"sandbox": box.info()})
        if rest == "/exec" and method == "POST":
            box.state = "running"
            return await self._exec(box, json.loads(body or b"{}"))
        if rest in ("/files", "/files/raw") and method == "GET":
            assert target is not None
            if not target.exists():
                return self._error(404, "not_found", f"could not read {fp}: no such file: {fp}")
            if target.is_dir():
                return self._error(400, "bad_request", f"could not read {fp}: {fp} is a folder; list it instead")
            data = target.read_bytes()
            if rest == "/files" and len(data) > self.max_file_bytes:
                return self._error(413, "too_large", "one file is at most 8 MiB through the API; the file is too large")
            return 200, data, {"Content-Type": "application/octet-stream"}
        if rest in ("/files", "/files/raw") and method == "PUT":
            assert target is not None
            data = body or b""
            if rest == "/files" and len(data) > self.max_file_bytes:
                return self._error(413, "too_large")
            if target.is_dir():
                return self._error(400, "bad_request", f"could not write {fp}: {fp} is a folder")
            if rest == "/files":
                target.parent.mkdir(parents=True, exist_ok=True)
            elif not target.parent.is_dir():
                return self._error(404, "not_found", "no such directory")
            target.write_bytes(data)
            return self._json(200, {"file": self._entry(target)})
        if rest == "/files/list" and method == "GET":
            assert target is not None
            if not target.exists():
                return self._error(404, "not_found", f"could not list {fp}: no such file: {fp}")
            if not target.is_dir():
                return self._json(200, {"files": [self._entry(target)]})
            return self._json(200, {"files": [self._entry(p) for p in sorted(target.iterdir())]})
        if rest == "/files/mkdir" and method == "POST":
            p = Path(json.loads(body or b"{}")["path"])
            p.mkdir(parents=True, exist_ok=True)
            return self._json(200, {"file": self._entry(p)})
        if rest == "/files" and method == "DELETE":
            assert target is not None
            if not target.exists():
                return self._error(404, "not_found", f"could not remove {fp}: no such file: {fp}")
            if target.is_dir():
                if any(target.iterdir()) and (query.get("recursive") or [""])[0] != "1":
                    return self._error(400, "bad_request", f"could not remove {fp}: {fp} is a folder with files in it")
                shutil.rmtree(target)
            else:
                target.unlink()
            return self._json(200, {"removed": fp})
        return self._error(404, "not_found", f"no route {method} {path}")

    async def _exec(self, box: FakeSandbox, data: dict[str, Any]) -> Any:
        self.exec_bodies.append(data)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"), "LC_ALL": "C"}
        if self._path_prefix:
            env["PATH"] = f"{self._path_prefix}:{env['PATH']}"
        for item in data.get("env") or []:
            key, _, value = item.partition("=")
            env[key] = value
        proc = await asyncio.create_subprocess_exec(
            *data["cmd"],
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd="/",
            start_new_session=True,
        )
        self._procs.add(proc)
        try:
            out, err = await proc.communicate()
        finally:
            self._procs.discard(proc)
        return self._json(
            200, {"exit": proc.returncode, "stdout": out.decode("utf-8", "replace"), "stderr": err.decode("utf-8", "replace")}
        )
