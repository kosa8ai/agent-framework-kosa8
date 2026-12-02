"""Shared fixtures: the mocked kosa8 API, a shell tool on it, a scripted chat client, and the gate for the live tier."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from agent_framework import BaseChatClient, ChatResponse, Content, FunctionInvocationLayer, Message

from agent_framework_kosa8 import Kosa8ShellTool

from .fake_kosa8 import FakeKosa8


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Run the live tier only with a non-empty ``KOSA8_API_KEY``."""
    if item.get_closest_marker("kosa8_live") is None:
        return
    if os.getenv("KOSA8_API_KEY"):  # pragma: no cover - live job
        return
    pytest.skip("requires a non-empty KOSA8_API_KEY")


# util-linux `setsid`, for hosts without one (macOS): a new session, forking first if already a group leader.
_SETSID = """#!{python}
import os, sys
try:
    os.setsid()
except OSError:
    if os.fork():
        os._exit(0)
    os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])
"""


@pytest.fixture(scope="session")
def setsid_dir(tmp_path_factory: pytest.TempPathFactory) -> str | None:
    if shutil.which("setsid"):
        return None
    bin_dir = tmp_path_factory.mktemp("bin")
    shim = bin_dir / "setsid"
    shim.write_text(_SETSID.format(python=sys.executable))
    shim.chmod(0o755)
    return str(bin_dir)


@pytest.fixture
async def fake(setsid_dir: str | None) -> AsyncIterator[FakeKosa8]:
    fake = FakeKosa8(path_prefix=setsid_dir)
    yield fake
    await fake.reap()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return (tmp_path / "workspace").resolve()


@pytest.fixture
def make_shell(fake: FakeKosa8, workspace: Path, tmp_path: Path) -> Any:
    def make(**kw: Any) -> Kosa8ShellTool:
        kw.setdefault("cloud", fake.cloud())
        kw.setdefault("workdir", str(workspace))
        kw.setdefault("run_dir", str((tmp_path / "run").resolve()))
        return Kosa8ShellTool(**kw)

    return make


@pytest.fixture
async def shell(make_shell: Any) -> AsyncIterator[Kosa8ShellTool]:
    sh = make_shell()
    yield sh
    await sh.close()


class ScriptedChatClient(FunctionInvocationLayer, BaseChatClient):
    """A chat client that answers with prepared responses, one per model call, and records what it was sent."""

    def __init__(self, responses: Sequence[ChatResponse]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.seen: list[list[Message]] = []

    def _inner_get_response(
        self, *, messages: Sequence[Message], stream: bool, options: Mapping[str, Any], **kwargs: Any
    ) -> Awaitable[ChatResponse]:
        assert not stream
        self.seen.append(list(messages))

        async def respond() -> ChatResponse:
            if self._responses:
                return self._responses.pop(0)
            return ChatResponse(messages=Message(role="assistant", contents=["done"]))

        return respond()


def call(name: str, call_id: str, **arguments: Any) -> ChatResponse:
    return ChatResponse(
        messages=Message(role="assistant", contents=[Content.from_function_call(call_id=call_id, name=name, arguments=arguments)])
    )


def say(text: str) -> ChatResponse:
    return ChatResponse(messages=Message(role="assistant", contents=[text]))


def function_results(messages: Sequence[Message]) -> dict[str, Any]:
    """call_id -> the result the agent sent back to the model."""
    out: dict[str, Any] = {}
    for message in messages:
        for content in message.contents:
            if content.type == "function_result":
                out[content.call_id] = content.result
    return out
