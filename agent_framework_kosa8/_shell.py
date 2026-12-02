"""`Kosa8ShellTool`: a Microsoft Agent Framework shell executor backed by a kosa8 Cloud microVM.

Agent Framework's ``agent-framework-tools`` package defines :class:`~agent_framework_tools.shell.ShellExecutor`,
the swappable backend for shell tools (``LocalShellTool`` on the host, ``DockerShellTool`` in a
container). This module implements it on kosa8 Cloud:

- ``start`` / ``close`` / ``async with``: create the sandbox (or attach to one) and delete it.
- ``run(command, timeout=...)``: a buffered kosa8 exec that starts a small ``sh`` wrapper and waits
  for it (see ``_exec.py``), returning the framework's :class:`ShellResult`.
- ``as_function()``: a ``FunctionTool`` with ``kind="shell"``, so ``client.get_shell_tool(func=...)``
  recognises it, exactly like the built-in shell tools.
- ``as_code_function()`` and ``as_file_functions()``: optional Python and file tools on the same sandbox.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import logging
import posixpath
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from agent_framework import Content, FunctionTool, tool
from agent_framework._tools import SHELL_TOOL_KIND_VALUE
from agent_framework_tools.shell import ShellCommandError, ShellPolicy, ShellRequest, ShellResult
from kosa8 import AsyncCloud, AsyncCloudSandbox
from kosa8.errors import Kosa8ApiError, Kosa8NotFoundError

from ._exec import CommandRunner, RunError, RunTimeout, check_env

logger = logging.getLogger(__name__)

OnClose = Literal["delete", "sleep", "keep"]
ApprovalMode = Literal["always_require", "never_require"]

#: Files at or under this size go through the plain files endpoint; larger ones use the streamed one.
PLAIN_FILE_LIMIT = 8 * 1024 * 1024
#: Exit code reported for a command killed by its timeout (as GNU ``timeout`` does).
TIMEOUT_EXIT_CODE = 124

_SHELL_DESCRIPTION = (
    "Execute a single shell command in an isolated kosa8 Cloud microVM sandbox (Linux, POSIX sh) and "
    "return its stdout, stderr, and exit code. Files and installed packages persist in the sandbox between "
    "calls; each command starts in a fresh shell in {workdir}, so `cd` and variables do not carry over."
)
_CODE_DESCRIPTION = (
    "Run a Python 3 program in an isolated kosa8 Cloud microVM sandbox and return its stdout, stderr, and "
    "exit code. Print what you want to see. Files written under {workdir} persist between calls."
)


def _egress_body(internet: bool | None, allow: Sequence[str] | None, presets: Sequence[str] | None) -> dict[str, Any] | None:
    body: dict[str, Any] = {}
    if internet is not None:
        body["internet"] = internet
    if allow is not None:
        body["allow"] = list(allow)
    if presets is not None:
        body["presets"] = list(presets)
    return body or None


def _validate_limit(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")


def _truncate(data: bytes, cap: int) -> tuple[str, bool]:
    """Keep the first and last halves of ``cap`` bytes, like the built-in shell tools."""
    if len(data) <= cap:
        return data.decode("utf-8", errors="replace"), False
    head, tail = data[: cap // 2], data[-(cap - cap // 2) :]
    omitted = len(data) - len(head) - len(tail)
    text = head.decode("utf-8", errors="replace") + f"\n[... {omitted} bytes truncated ...]\n" + tail.decode("utf-8", errors="replace")
    return text, True


class _ShellText(str):
    """Model-facing text that keeps the structured :class:`ShellResult` for the result parser."""

    shell_result: ShellResult

    def __new__(cls, result: ShellResult) -> _ShellText:
        value = super().__new__(cls, result.format_for_model())
        value.shell_result = result
        return value


def _parse_result(result: Any) -> str | list[Content]:
    """Keep stdout, stderr and the exit code next to the text, as the built-in shell tools do."""
    if not isinstance(result, _ShellText):
        return str(result)
    r = result.shell_result
    return [
        Content.from_text(
            str(result),
            additional_properties={
                "stdout": r.stdout,
                "stderr": r.stderr,
                "exit_code": r.exit_code,
                "truncated": r.truncated,
                "timed_out": r.timed_out,
            },
        )
    ]


class Kosa8ShellTool:
    """Run an Agent Framework agent's shell commands in a kosa8 Cloud microVM sandbox.

    Implements the ``ShellExecutor`` protocol from ``agent-framework-tools`` (``start``, ``close``,
    ``run``, ``async with``) and vends the shell as a ``FunctionTool``::

        from agent_framework import Agent
        from agent_framework.openai import OpenAIChatClient
        from agent_framework_kosa8 import Kosa8ShellTool

        client = OpenAIChatClient(model="gpt-5.4-nano")
        async with Kosa8ShellTool(ttl_s=3600) as shell:
            agent = Agent(client=client, tools=[client.get_shell_tool(func=shell.as_function())])
            print(await agent.run("Write fizzbuzz.py, run it and show the output."))

    The sandbox is created on first use (or by :meth:`start`) and deleted by :meth:`close`, so files
    and installed packages last between commands. Each command runs in a fresh ``sh`` in ``workdir``.

    **The microVM is the boundary.** Commands never run on your machine, so ``approval_mode``
    defaults to ``"never_require"``. Pass ``"always_require"`` to have a person approve each command.

    Args:
        sandbox_id: Attach to an existing kosa8 sandbox instead of creating one.
        api_key: kosa8 Cloud API key. Defaults to ``KOSA8_API_KEY``, then the key ``kosa8 login`` saved.
        base_url: API address. Defaults to ``KOSA8_CLOUD_URL``, then ``https://api.kosa8.com``.
        cloud: A ready ``kosa8.AsyncCloud`` to use instead (you close it).
        template: kosa8 template for a new sandbox (default ``"python"``: Python 3.12 and a POSIX shell).
        image: OCI image for a new sandbox, instead of a template.
        size: vCPU x GiB for a new sandbox, such as ``"2x4"``.
        region: ``"us-ash1"``, ``"eu-hel1"``, ``"us"`` or ``"eu"``. Chosen by kosa8 when unset.
        ttl_s: Lifetime in seconds: kosa8 deletes the sandbox this long after it starts, even if
            :meth:`close` never runs. Recommended.
        sleep_after_s: Idle seconds before the sandbox sleeps; the next command wakes it.
        persistent: Run every command in one long-lived container, so the whole filesystem and
            background processes last between commands (otherwise only ``/workspace`` is promised).
        env: Environment for every command. Sent with each command, never stored on the sandbox.
        internet: ``False`` turns off the open internet for a new sandbox.
        egress_allow: Hosts a new sandbox may reach.
        egress_presets: Named host sets a new sandbox may reach, such as ``"pypi"``.
        secrets: Names of org secrets a new sandbox holds (set in the kosa8 dashboard or CLI).
        labels: Labels stored on a new sandbox.
        name: Name stored on a new sandbox.
        workdir: Directory commands start in, created when the sandbox starts. Relative file paths
            resolve against it. Default ``/workspace``.
        on_close: What :meth:`close` does with the sandbox: ``"delete"``, ``"sleep"`` or ``"keep"``.
            Defaults to ``"delete"`` for a sandbox this object created and ``"keep"`` for one it attached to.
        policy: A ``ShellPolicy`` applied before each command (a pre-filter, not a boundary).
        timeout: Per-command timeout in seconds, enforced inside the sandbox. ``None`` disables. Default 30 s.
        max_stdout_bytes: Bytes of stdout returned to the model (head and tail kept). Default 64 KiB.
        max_stderr_bytes: Bytes of stderr returned to the model (head and tail kept). Default 64 KiB.
        approval_mode: ``FunctionTool.approval_mode`` for the vended tools. Default ``"never_require"``.
        on_command: Audit hook called with each command that passes the policy.
        run_dir: Where the command wrapper keeps its run files inside the sandbox.
    """

    def __init__(
        self,
        sandbox_id: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        cloud: AsyncCloud | None = None,
        template: str | None = "python",
        image: str | None = None,
        size: str | None = None,
        region: str | None = None,
        ttl_s: int | None = None,
        sleep_after_s: int | None = None,
        persistent: bool | None = None,
        env: Mapping[str, str] | None = None,
        internet: bool | None = None,
        egress_allow: Sequence[str] | None = None,
        egress_presets: Sequence[str] | None = None,
        secrets: Sequence[str] | None = None,
        labels: Mapping[str, str] | None = None,
        name: str | None = None,
        workdir: str = "/workspace",
        on_close: OnClose | None = None,
        policy: ShellPolicy | None = None,
        timeout: float | None = 30.0,
        max_stdout_bytes: int = 64 * 1024,
        max_stderr_bytes: int = 64 * 1024,
        approval_mode: ApprovalMode = "never_require",
        on_command: Callable[[str], None] | None = None,
        run_dir: str = "/tmp/.agent-framework-kosa8",
    ) -> None:
        if not workdir.startswith("/"):
            raise ValueError(f"workdir must be an absolute path, got {workdir!r}")
        if on_close not in (None, "delete", "sleep", "keep"):
            raise ValueError(f"on_close must be 'delete', 'sleep' or 'keep', got {on_close!r}")
        if approval_mode not in ("always_require", "never_require"):
            raise ValueError(f"approval_mode must be 'always_require' or 'never_require', got {approval_mode!r}")
        _validate_limit(max_stdout_bytes, "max_stdout_bytes")
        _validate_limit(max_stderr_bytes, "max_stderr_bytes")
        self.workdir = posixpath.normpath(workdir)
        self._env = check_env(env)
        self._sandbox_id = sandbox_id
        self._attached = sandbox_id is not None
        self.on_close: OnClose = on_close or ("keep" if self._attached else "delete")
        create: dict[str, Any] = {
            "template": None if image else template,
            "image": image,
            "size": size,
            "region": region,
            "ttl_s": ttl_s,
            "sleep_after_s": sleep_after_s,
            "persistent": persistent,
            "egress": _egress_body(internet, egress_allow, egress_presets),
            "secrets": list(secrets) if secrets is not None else None,
            "labels": dict(labels) if labels else None,
            "name": name,
        }
        self._create_kwargs = {k: v for k, v in create.items() if v is not None}
        self._own_cloud = cloud is None
        self._cloud = cloud if cloud is not None else AsyncCloud(api_key, base_url=base_url)
        self._box: AsyncCloudSandbox | None = AsyncCloudSandbox(self._cloud, {"id": sandbox_id, "state": "running"}) if sandbox_id else None
        self._policy = policy or ShellPolicy()
        self._timeout = timeout
        self._max_stdout_bytes = max_stdout_bytes
        self._max_stderr_bytes = max_stderr_bytes
        self._approval_mode: ApprovalMode = approval_mode
        self._on_command = on_command
        self._ready = False
        self._closed = False
        self._lock: asyncio.Lock | None = None
        self._runner = CommandRunner(self._exec_request, run_root=run_dir)

    def __repr__(self) -> str:
        return f"Kosa8ShellTool(sandbox_id={self._sandbox_id!r}, workdir={self.workdir!r})"

    # ------------------------------------------------------------------ kosa8 specifics

    @property
    def cloud(self) -> AsyncCloud:
        """The ``kosa8.AsyncCloud`` client this tool uses."""
        return self._cloud

    @property
    def sandbox_id(self) -> str | None:
        """The kosa8 sandbox id (``sbx_...``), or ``None`` before the sandbox is created."""
        return self._sandbox_id

    @property
    def sandbox(self) -> AsyncCloudSandbox | None:
        """The ``kosa8.AsyncCloudSandbox`` behind this tool, for kosa8 features the framework has no call for."""
        return self._box

    # ------------------------------------------------------------------ lifecycle (ShellExecutor)

    async def start(self) -> None:
        """Create the kosa8 sandbox (or check the attached one) and its working directory. Idempotent."""
        await self._ensure()

    async def close(self) -> None:
        """Apply ``on_close`` to the sandbox (delete it by default) and close the HTTP client if this object opened it.

        A sandbox that is already gone counts as deleted. Safe to call more than once.
        """
        if self._closed:
            return
        self._closed = True
        box, self._box = self._box, None
        self._ready = False
        try:
            if box is not None:
                if self.on_close == "delete":
                    try:
                        await box.delete()
                    except Kosa8NotFoundError:
                        pass
                elif self.on_close == "sleep":
                    await box.sleep()
        finally:
            if self._own_cloud:
                await self._cloud.aclose()

    async def __aenter__(self) -> Kosa8ShellTool:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def _ensure(self) -> AsyncCloudSandbox:
        if self._closed:
            raise RuntimeError("this Kosa8ShellTool is closed")
        if self._ready and self._box is not None:
            return self._box
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self._ready and self._box is not None:
                return self._box
            if self._box is None:
                self._box = await self._cloud.sandboxes.create(**self._create_kwargs)
                self._sandbox_id = self._box.id
                logger.debug("sandbox_id=<%s> | created kosa8 sandbox", self._box.id)
            else:
                # Checks the attached sandbox exists; a sleeping one wakes on the exec below.
                await self._box.refresh()
            out = await self._box.exec(["mkdir", "-p", "--", self.workdir])
            if out.exit_code != 0:
                raise OSError(f"could not create {self.workdir} in kosa8 sandbox {self._box.id}: {out.stderr.strip()}")
            self._ready = True
            return self._box

    async def _exec_request(self, argv: list[str], env: Mapping[str, str]) -> Any:
        box = await self._ensure()
        return await box.exec(argv, env=dict(env) if env else None)

    def _abs(self, path: str) -> str:
        if not path:
            raise ValueError("a path is required")
        return posixpath.normpath(path if path.startswith("/") else posixpath.join(self.workdir, path))

    # ------------------------------------------------------------------ execution (ShellExecutor)

    async def run(self, command: str, *, timeout: float | None = None) -> ShellResult:
        """Run ``command`` under ``sh -c`` in ``workdir`` inside the sandbox and return its :class:`ShellResult`.

        Applies the policy and the audit hook, not approval (the framework handles approval for the
        tool returned by :meth:`as_function`). ``timeout`` overrides the configured one; it is enforced
        inside the sandbox, where the command's whole process group is killed. A timed-out command
        returns ``timed_out=True`` and exit code 124.

        Raises:
            ShellCommandError: If the policy rejects the command.
            OSError: If kosa8 could not start the command or answered something unexpected.
            kosa8.errors.Kosa8Error: If the kosa8 API refused the request.
        """
        decision = self._policy.evaluate(ShellRequest(command=command, workdir=self.workdir))
        if decision.decision == "deny":
            raise ShellCommandError(f"Command rejected by policy: {decision.reason}")
        if self._on_command is not None:
            try:
                self._on_command(command)
            except Exception:
                logger.exception("on_command hook raised")
        effective = self._timeout if timeout is None else timeout
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            out = await self._runner.run(command, cwd=self.workdir, env=self._env, timeout=effective)
        except RunTimeout:
            return ShellResult(
                stdout="", stderr="", exit_code=TIMEOUT_EXIT_CODE, duration_ms=int((loop.time() - started) * 1000), timed_out=True
            )
        except RunError as e:
            raise OSError(str(e)) from e
        stdout, out_cut = _truncate(out.stdout, self._max_stdout_bytes)
        stderr, err_cut = _truncate(out.stderr, self._max_stderr_bytes)
        return ShellResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=TIMEOUT_EXIT_CODE if out.timed_out else out.exit_code,
            duration_ms=int((loop.time() - started) * 1000),
            truncated=out_cut or err_cut,
            timed_out=out.timed_out,
        )

    async def run_python(self, code: str, *, timeout: float | None = None) -> ShellResult:
        """Run a Python 3 program in the sandbox (``python3 -`` in ``workdir``). The code is passed base64-encoded."""
        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        return await self.run(f"printf %s '{encoded}' | base64 -d | python3 -", timeout=timeout)

    # ------------------------------------------------------------------ files (kosa8 files API)

    async def read_file(self, path: str) -> bytes:
        """Read a file through the kosa8 files API. Relative paths resolve against ``workdir``.

        Raises:
            FileNotFoundError: If the file does not exist.
            IsADirectoryError: If ``path`` is a directory.
            PermissionError: If kosa8 refuses access to the path.
            OSError: For other kosa8 errors.
        """
        full = self._abs(path)
        box = await self._ensure()
        try:
            try:
                return await box.files.read(full)
            except Kosa8ApiError as e:
                if e.status != 413 and "too large" not in str(e).lower():
                    raise
                return await box.files.read_raw(full)
        except Kosa8ApiError as e:
            raise self._file_error(e, path) from e

    async def write_file(self, path: str, content: bytes | str) -> None:
        """Create or replace a file through the kosa8 files API. Parent directories are created."""
        full = self._abs(path)
        box = await self._ensure()
        data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        try:
            if len(data) <= PLAIN_FILE_LIMIT:
                await box.files.write(full, data)
            else:
                parent = posixpath.dirname(full)
                if parent and parent != "/":
                    await box.files.mkdir(parent)
                await box.files.write_raw(full, data)
        except Kosa8ApiError as e:
            raise self._file_error(e, path) from e

    async def list_files(self, path: str = ".") -> list[dict[str, Any]]:
        """List a directory through the kosa8 files API: dicts with ``name``, ``path``, ``type`` and ``size``."""
        full = self._abs(path)
        box = await self._ensure()
        try:
            entries = await box.files.list(full)
        except Kosa8ApiError as e:
            raise self._file_error(e, path) from e
        return [e for e in entries if e.get("name") not in (None, "", ".", "..")]

    async def remove_file(self, path: str, *, recursive: bool = False) -> None:
        """Remove a file (or, with ``recursive=True``, a directory) through the kosa8 files API."""
        full = self._abs(path)
        box = await self._ensure()
        try:
            await box.files.delete(full, recursive=recursive)
        except Kosa8ApiError as e:
            raise self._file_error(e, path) from e

    @staticmethod
    def _file_error(e: Kosa8ApiError, path: str) -> OSError:
        message = str(e)
        lowered = message.lower()
        if isinstance(e, Kosa8NotFoundError) or e.status == 404:
            return FileNotFoundError(errno.ENOENT, "No such file or directory", path)
        if "is a folder" in lowered or "is a directory" in lowered:
            return IsADirectoryError(errno.EISDIR, "Is a directory", path)
        if e.status == 403 and "permission" in lowered:
            return PermissionError(errno.EACCES, "Permission denied", path)
        return OSError(message)

    # ------------------------------------------------------------------ Agent Framework wiring

    def as_function(self, *, name: str = "run_shell", description: str | None = None) -> FunctionTool:
        """Return a ``FunctionTool`` bound to this sandbox, with ``kind="shell"``.

        Provider factories such as ``OpenAIChatClient.get_shell_tool(func=...)`` recognise it as a
        local shell; any chat client can also take it directly in ``tools=[...]``.
        """

        async def _run_shell(command: str) -> str:
            try:
                result = await self.run(command)
            except ShellCommandError as exc:
                return str(exc)
            return _ShellText(result)

        text = description or _SHELL_DESCRIPTION.format(workdir=self.workdir)
        _run_shell.__doc__ = text
        return tool(
            func=_run_shell,
            name=name,
            description=text,
            approval_mode=self._approval_mode,
            kind=SHELL_TOOL_KIND_VALUE,
            result_parser=_parse_result,
        )

    def as_code_function(self, *, name: str = "execute_python", description: str | None = None) -> FunctionTool:
        """Return a ``FunctionTool`` that runs a Python 3 program in this sandbox."""

        async def _execute_python(code: str) -> str:
            try:
                result = await self.run_python(code)
            except ShellCommandError as exc:
                return str(exc)
            return _ShellText(result)

        text = description or _CODE_DESCRIPTION.format(workdir=self.workdir)
        _execute_python.__doc__ = text
        return tool(func=_execute_python, name=name, description=text, approval_mode=self._approval_mode, result_parser=_parse_result)

    def as_file_functions(self) -> list[FunctionTool]:
        """Return ``read_file``, ``write_file`` and ``list_files`` tools on this sandbox (paths relative to ``workdir``)."""
        where = f"in the kosa8 sandbox (relative paths start at {self.workdir})"
        cap = self._max_stdout_bytes

        async def read_file(path: str) -> str:
            try:
                data = await self.read_file(path)
            except OSError as exc:
                return f"error: {exc}"
            text, cut = _truncate(data, cap)
            return text + ("\n[file truncated]" if cut else "")

        async def write_file(path: str, content: str) -> str:
            try:
                await self.write_file(path, content)
            except OSError as exc:
                return f"error: {exc}"
            return f"wrote {len(content.encode('utf-8'))} bytes to {self._abs(path)}"

        async def list_files(path: str = ".") -> str:
            try:
                entries = await self.list_files(path)
            except OSError as exc:
                return f"error: {exc}"
            lines = [f"{e.get('name')}{'/' if e.get('type') == 'dir' else ''}\t{e.get('size', '')}" for e in entries]
            return "\n".join(lines) or "(empty)"

        return [
            tool(func=read_file, name="read_file", description=f"Read a UTF-8 text file {where}.", approval_mode=self._approval_mode),
            tool(
                func=write_file,
                name="write_file",
                description=f"Create or replace a text file {where}; parent folders are created.",
                approval_mode=self._approval_mode,
            ),
            tool(func=list_files, name="list_files", description=f"List a directory {where}.", approval_mode=self._approval_mode),
        ]

    def as_tools(self) -> list[FunctionTool]:
        """All the tools: ``run_shell``, ``execute_python``, ``read_file``, ``write_file`` and ``list_files``."""
        return [self.as_function(), self.as_code_function(), *self.as_file_functions()]
