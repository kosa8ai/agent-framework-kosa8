"""kosa8 Cloud microVM sandboxes for Microsoft Agent Framework.

``Kosa8ShellTool`` implements Agent Framework's ``ShellExecutor`` protocol on a kosa8 Cloud sandbox
and vends shell, Python and file tools bound to it.
"""

from __future__ import annotations

from ._shell import Kosa8ShellTool

__version__ = "0.1.0"

__all__ = ["Kosa8ShellTool", "__version__"]
