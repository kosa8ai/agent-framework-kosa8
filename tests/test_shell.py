"""Unit tests for Kosa8ShellTool against the mocked kosa8 API (tests/fake_kosa8.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from agent_framework import Agent, FunctionTool
from agent_framework._tools import SHELL_TOOL_KIND_VALUE
from agent_framework_tools.shell import ShellCommandError, ShellExecutor, ShellPolicy, ShellResult

from agent_framework_kosa8 import Kosa8ShellTool

from .conftest import ScriptedChatClient, call, function_results, say
from .fake_kosa8 import FakeKosa8

# ---- construction and lifecycle ----


def test_is_a_shell_executor() -> None:
    assert isinstance(Kosa8ShellTool(api_key="k8c_live_x"), ShellExecutor)


def test_rejects_bad_options() -> None:
    with pytest.raises(ValueError, match="absolute"):
        Kosa8ShellTool(workdir="workspace", api_key="k8c_live_x")
    with pytest.raises(ValueError, match="on_close"):
        Kosa8ShellTool(on_close="explode", api_key="k8c_live_x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="approval_mode"):
        Kosa8ShellTool(approval_mode="sometimes", api_key="k8c_live_x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="environment variable"):
        Kosa8ShellTool(env={"BAD KEY": "1"}, api_key="k8c_live_x")
    with pytest.raises(ValueError, match="max_stdout_bytes"):
        Kosa8ShellTool(max_stdout_bytes=0, api_key="k8c_live_x")


async def test_creates_lazily_with_options_and_deletes_on_close(fake: FakeKosa8, make_shell: Any, workspace: Path) -> None:
    sh = make_shell(ttl_s=600, labels={"purpose": "test"}, size="2x4", internet=False, egress_presets=["pypi"], name="af")
    assert sh.sandbox_id is None
    assert fake.count("POST", "/v1/sandboxes") == 0
    result = await sh.run("echo hi")
    assert result.stdout == "hi\n"
    assert workspace.is_dir()
    [box] = fake.sandboxes.values()
    assert sh.sandbox_id == box.id
    assert box.create_body["ttl_s"] == 600
    assert box.create_body["labels"] == {"purpose": "test"}
    assert box.create_body["size"] == "2x4"
    assert box.create_body["template"] == "python"
    assert box.create_body["egress"] == {"internet": False, "presets": ["pypi"]}
    await sh.close()
    assert box.state == "deleted"
    await sh.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        await sh.run("echo again")


async def test_context_manager_starts_and_deletes(fake: FakeKosa8, make_shell: Any) -> None:
    async with make_shell() as sh:
        assert sh.sandbox_id is not None
        box = fake.sandboxes[sh.sandbox_id]
        assert box.state == "running"
    assert box.state == "deleted"


async def test_attached_sandbox_is_kept_by_default(fake: FakeKosa8, make_shell: Any) -> None:
    async with make_shell() as owner:
        owner.on_close = "keep"
        sbx = owner.sandbox_id
    attached = make_shell(sandbox_id=sbx)
    assert attached.on_close == "keep"
    assert (await attached.run("echo attached")).stdout == "attached\n"
    await attached.close()
    assert fake.sandboxes[sbx].state == "running"
    sleeper = make_shell(sandbox_id=sbx, on_close="sleep")
    await sleeper.start()
    await sleeper.close()
    assert fake.sandboxes[sbx].state == "sleeping"


async def test_close_tolerates_a_gone_sandbox(fake: FakeKosa8, make_shell: Any) -> None:
    sh = make_shell()
    await sh.start()
    fake.sandboxes[sh.sandbox_id].state = "deleted"
    await sh.close()


# ---- execution ----


async def test_run_returns_shell_result(shell: Kosa8ShellTool, workspace: Path) -> None:
    result = await shell.run("pwd; echo oops >&2; exit 3")
    assert isinstance(result, ShellResult)
    assert result.stdout == f"{workspace}\n"
    assert result.stderr == "oops\n"
    assert result.exit_code == 3
    assert not result.timed_out and not result.truncated
    assert result.duration_ms >= 0


async def test_files_persist_but_cd_does_not(shell: Kosa8ShellTool, workspace: Path) -> None:
    await shell.run("mkdir sub && cd sub && echo data > f.txt")
    assert (workspace / "sub" / "f.txt").read_text() == "data\n"
    assert (await shell.run("pwd")).stdout == f"{workspace}\n"


async def test_env_is_sent_with_each_command(make_shell: Any, fake: FakeKosa8) -> None:
    async with make_shell(env={"GREETING": "hello"}) as sh:
        assert (await sh.run('echo "$GREETING"')).stdout == "hello\n"
        assert not fake.sandboxes[sh.sandbox_id].create_body.get("env")


async def test_timeout_kills_and_reports(shell: Kosa8ShellTool) -> None:
    result = await shell.run("sleep 30; echo late", timeout=1)
    assert result.timed_out
    assert result.exit_code == 124
    assert "late" not in result.stdout


async def test_output_is_truncated_head_and_tail(make_shell: Any) -> None:
    async with make_shell(max_stdout_bytes=100) as sh:
        result = await sh.run("printf 'A%.0s' $(seq 1 500); printf 'Z%.0s' $(seq 1 500)")
    assert result.truncated
    assert result.stdout.startswith("A" * 50)
    assert result.stdout.endswith("Z" * 50)
    assert "truncated" in result.stdout


async def test_large_command_is_staged(shell: Kosa8ShellTool) -> None:
    payload = "x" * 80_000
    result = await shell.run(f"printf %s '{payload}' | wc -c")
    assert result.stdout.strip() == "80000"


async def test_policy_and_audit_hook(make_shell: Any, fake: FakeKosa8) -> None:
    seen: list[str] = []
    async with make_shell(policy=ShellPolicy(denylist=[r"rm\s+-rf"]), on_command=seen.append) as sh:
        with pytest.raises(ShellCommandError):
            await sh.run("rm -rf /")
        await sh.run("echo fine")
    assert seen == ["echo fine"]


async def test_run_python(shell: Kosa8ShellTool) -> None:
    result = await shell.run_python("import sys\nprint(sum(range(10)))\nprint('it''s', file=sys.stderr)\n")
    assert result.stdout == "45\n"
    assert result.stderr == "its\n"
    assert result.exit_code == 0


async def test_api_error_surfaces(shell: Kosa8ShellTool, fake: FakeKosa8) -> None:
    await shell.start()
    fake.fail("POST", "/exec", 500, "host_failed", times=10)
    from kosa8.errors import Kosa8Error

    with pytest.raises((Kosa8Error, OSError)):
        await shell.run("echo hi")


# ---- files ----


async def test_file_round_trip(shell: Kosa8ShellTool, workspace: Path) -> None:
    await shell.write_file("dir/a.txt", "hello")
    assert (workspace / "dir" / "a.txt").read_text() == "hello"
    assert await shell.read_file("dir/a.txt") == b"hello"
    assert await shell.read_file(str(workspace / "dir" / "a.txt")) == b"hello"
    names = {e["name"]: e["type"] for e in await shell.list_files("dir")}
    assert names == {"a.txt": "file"}
    await shell.remove_file("dir/a.txt")
    with pytest.raises(FileNotFoundError):
        await shell.read_file("dir/a.txt")
    with pytest.raises(IsADirectoryError):
        await shell.read_file("dir")
    await shell.remove_file("dir", recursive=True)
    assert not (workspace / "dir").exists()


# ---- Agent Framework wiring ----


def test_as_function_is_a_shell_tool(shell: Kosa8ShellTool) -> None:
    fn = shell.as_function()
    assert isinstance(fn, FunctionTool)
    assert fn.name == "run_shell"
    assert fn.kind == SHELL_TOOL_KIND_VALUE
    assert fn.approval_mode == "never_require"
    assert "kosa8" in fn.description
    assert Kosa8ShellTool(api_key="k8c_live_x", approval_mode="always_require").as_function().approval_mode == "always_require"
    assert [t.name for t in shell.as_tools()] == ["run_shell", "execute_python", "read_file", "write_file", "list_files"]


async def test_agent_drives_the_sandbox(shell: Kosa8ShellTool, workspace: Path) -> None:
    client = ScriptedChatClient(
        [
            call("write_file", "c1", path="hello.py", content="print('hi from kosa8')\n"),
            call("run_shell", "c2", command="python3 hello.py && ls"),
            call("execute_python", "c3", code="print(6 * 7)"),
            call("read_file", "c4", path="hello.py"),
            call("list_files", "c5", path="."),
            call("run_shell", "c6", command="exit 7"),
            say("all done"),
        ]
    )
    agent = Agent(client=client, tools=shell.as_tools())
    response = await agent.run("Write hello.py and run it.")
    assert response.text == "all done"
    results = function_results(client.seen[-1])
    flat = {k: json.dumps(v, default=str) for k, v in results.items()}
    assert "wrote" in flat["c1"]
    assert "hi from kosa8" in flat["c2"] and "hello.py" in flat["c2"]
    assert "42" in flat["c3"]
    assert "print('hi from kosa8')" in flat["c4"]
    assert "hello.py" in flat["c5"]
    assert "exit_code: 7" in flat["c6"]


async def test_agent_shell_reports_policy_rejection(make_shell: Any) -> None:
    async with make_shell(policy=ShellPolicy(denylist=[r"^curl\b"])) as sh:
        client = ScriptedChatClient([call("run_shell", "c1", command="curl example.com"), say("ok")])
        agent = Agent(client=client, tools=[sh.as_function()])
        await agent.run("fetch it")
    assert "rejected by policy" in json.dumps(function_results(client.seen[-1]), default=str)


async def test_always_require_asks_for_approval(make_shell: Any, fake: FakeKosa8) -> None:
    async with make_shell(approval_mode="always_require") as sh:
        client = ScriptedChatClient([call("run_shell", "c1", command="echo hi")])
        agent = Agent(client=client, tools=[sh.as_function()])
        response = await agent.run("say hi")
        assert len(response.user_input_requests) == 1
    assert not any("echo hi" in json.dumps(body) for body in fake.exec_bodies)
