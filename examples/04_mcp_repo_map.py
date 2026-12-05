"""Call local MCP tools directly and build a compact map of a sample repo."""

from pathlib import Path
from tempfile import TemporaryDirectory

from orch.ast_compressor import RepoMapExtractor, truncate_terminal_output
from orch.mcp_server import SharedMCPServer
from orch.storage import BlackboardStore


def main() -> None:
    with TemporaryDirectory(prefix="orch-mcp-example-") as temporary:
        root = Path(temporary)
        source = root / "sample.py"
        source.write_text(
            "class Greeter:\n"
            "    def greet(self, name: str) -> str:\n"
            "        return f'Hello, {name}'\n\n"
            "async def load_name(user_id: int) -> str:\n"
            "    return str(user_id)\n",
            encoding="utf-8",
        )

        store = BlackboardStore(root / "state.db")
        server = SharedMCPServer(store, root)
        print(
            "Published contract:",
            server.dispatch_tool(
                "example-agent",
                "publish_contract",
                {"contract_key": "sample.greeting", "summary": "Greeter returns a greeting"},
            ),
        )
        print(
            "New events:",
            server.dispatch_tool("another-agent", "get_delta_events", {"last_seen_id": 0}),
        )
        print("Repository map:", server.dispatch_tool("example-agent", "get_repo_map", {}))

        extractor = RepoMapExtractor()
        print("Python signatures:", extractor.extract_python_signatures(source.read_text(encoding="utf-8")))
        print("Passing command output:", truncate_terminal_output("1 passed in 0.01s\n", "", 0))
        print("Failing command output:", truncate_terminal_output("", "AssertionError: example", 1))


if __name__ == "__main__":
    main()
