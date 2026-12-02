# Changelog

## 0.1.0

- First version: `Kosa8ShellTool`, an Agent Framework `ShellExecutor` (from `agent-framework-tools`) on kosa8 Cloud microVMs, tested against `agent-framework-core` 1.26.0 and `agent-framework-tools` 1.0.0b261112.
- `as_function()` vends a `kind="shell"` `FunctionTool` (works with `client.get_shell_tool(func=...)`); `as_code_function()` adds `execute_python`; `as_file_functions()` adds `read_file`, `write_file` and `list_files`; `as_tools()` returns all five.
- Commands run over kosa8 buffered exec through a small `sh` wrapper, so they can outlive one 90 s request; `timeout` kills the command's process group inside the sandbox. `ShellPolicy`, `on_command`, and stdout/stderr byte limits work as in the built-in shell tools.
- Files through the kosa8 files API (the streamed endpoint past 8 MiB).
- The sandbox is created on first use and deleted by `close()` (or `async with`); attach to an existing one with `Kosa8ShellTool("sbx_...")`.
