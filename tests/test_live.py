"""Live tier: real kosa8 Cloud sandboxes. Skipped unless KOSA8_API_KEY is set.

Every sandbox gets a short lifetime (``ttl_s``) and a label, and is deleted when its test ends, so a
crashed run cannot leak one for long.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

import pytest
from agent_framework import Agent
from kosa8 import AsyncCloud
from kosa8.errors import Kosa8NotFoundError

from agent_framework_kosa8 import Kosa8ShellTool

from .conftest import ScriptedChatClient, call, function_results, say

pytestmark = pytest.mark.kosa8_live

TTL_S = 600
LABELS = {"purpose": "agent-framework-kosa8-tests"}
BASE_URL = os.getenv("KOSA8_CLOUD_URL") or None
GONE = ("deleted", "deleting", "stopped", "stopping", "gone")


async def state_of(sandbox_id: str) -> str:
    """The sandbox's state, or "gone" once kosa8 no longer knows it."""
    async with AsyncCloud(base_url=BASE_URL) as cloud:
        try:
            return (await cloud.sandboxes.get(sandbox_id)).state
        except Kosa8NotFoundError:
            return "gone"


def live(**kw: Any) -> Kosa8ShellTool:
    kw.setdefault("ttl_s", TTL_S)
    kw.setdefault("labels", LABELS)
    kw.setdefault("base_url", BASE_URL)
    return Kosa8ShellTool(**kw)


@pytest.fixture
async def shell() -> AsyncIterator[Kosa8ShellTool]:
    sh = live()
    try:
        yield sh
    finally:
        await sh.close()


async def test_exec_files_and_delete(shell: Kosa8ShellTool) -> None:
    result = await shell.run('python3 -c "print(2+2)"')
    assert (result.exit_code, result.stdout) == (0, "4\n")
    sid = shell.sandbox_id
    assert sid and sid.startswith("sbx_")

    out = await shell.run("echo out; echo err >&2; exit 2")
    assert (out.stdout, out.stderr, out.exit_code) == ("out\n", "err\n", 2)
    assert (await shell.run("mkdir -p sub && cd sub && pwd")).stdout == "/workspace/sub\n"
    assert (await shell.run("pwd")).stdout == "/workspace\n"

    code = await shell.run_python("import platform; print(platform.python_version()[:2])")
    assert code.stdout == "3.\n"

    await shell.write_file("/workspace/notes/hello.txt", "hello from agent-framework-kosa8\n")
    assert await shell.read_file("notes/hello.txt") == b"hello from agent-framework-kosa8\n"
    assert (await shell.run("cat notes/hello.txt")).stdout == "hello from agent-framework-kosa8\n"
    blob = bytes(range(256)) * 64
    await shell.write_file("bin/blob.dat", blob)
    assert await shell.read_file("bin/blob.dat") == blob
    names = {e["name"]: e["type"] for e in await shell.list_files("/workspace")}
    assert names["notes"] == "dir" and names["bin"] == "dir"
    with pytest.raises(FileNotFoundError):
        await shell.read_file("notes/missing.txt")
    with pytest.raises(IsADirectoryError):
        await shell.read_file("notes")
    await shell.remove_file("notes/hello.txt")
    with pytest.raises(FileNotFoundError):
        await shell.read_file("notes/hello.txt")

    await shell.close()
    assert await state_of(sid) in GONE


async def test_env_timeout_and_long_command(shell: Kosa8ShellTool) -> None:
    async with live(env={"GREETING": "hi there"}) as sh:
        assert (await sh.run('echo "$GREETING"')).stdout == "hi there\n"
    timed = await shell.run("sleep 30; touch late-timeout", timeout=2)
    assert timed.timed_out and timed.exit_code == 124
    out = await shell.run("sleep 95; echo survived; ls late-* 2>/dev/null | wc -l", timeout=150)
    assert out.stdout == "survived\n0\n"


async def test_agent_runs_in_kosa8() -> None:
    """A real Agent Framework agent loop (scripted chat client, no LLM) whose tools run in a kosa8 Cloud sandbox."""
    client = ScriptedChatClient(
        [
            call(
                "write_file",
                "c1",
                path="fizz.py",
                content="print(' '.join('Fizz'*(i%3==0)+'Buzz'*(i%5==0) or str(i) for i in range(1,16)))\n",
            ),
            call("run_shell", "c2", command="python3 fizz.py && uname -s"),
            call("execute_python", "c3", code="import os; print(sorted(os.listdir('.')))"),
            call("read_file", "c4", path="fizz.py"),
            say("done"),
        ]
    )
    async with live() as sh:
        agent = Agent(client=client, instructions="Work in the sandbox.", tools=sh.as_tools())
        response = await agent.run("Write fizzbuzz, run it, show the output.")
        sid = sh.sandbox_id
        assert response.text == "done"
        results = {k: json.dumps(v, default=str) for k, v in function_results(client.seen[-1]).items()}
        assert "1 2 Fizz 4 Buzz Fizz 7 8 Fizz Buzz 11 Fizz 13 14 FizzBuzz" in results["c2"]
        assert "Linux" in results["c2"] and "exit_code: 0" in results["c2"]
        assert "fizz.py" in results["c3"]
        assert "Fizz" in results["c4"]
    assert sid is not None
    assert await state_of(sid) in GONE
