"""The impossible-pair check as a tool that any AI agent can call (Model Context Protocol).

    pip install mcp
    python /path/to/mcp_server.py                   # the command to give to your MCP client, for example Gemini CLI or Google ADK

cloud_run/app.py offers the same tool over HTTP.

The table is read on this computer. Only the summary numbers go back to the agent.
"""
import pandas as pd
from mcp.server import MCPServer

import impossible

server = MCPServer("impossible-pairs", instructions="Before you claim that a signal predicts an outcome within individuals, check the claim with check_claim.")


@server.tool()
def check_claim(csv_path: str, gap: float | None = None) -> dict:
    """Tests a claim of the form "this signal predicts this outcome" on a CSV with the columns individual, time,
    outcome and one or more signals. Pairs each signal with other individuals' outcomes, where a yes must be false.
    Report the claim only if "supported" is true. gap: the largest time difference for matching two individuals."""
    try:
        return impossible.check(pd.read_csv(csv_path), gap)
    except (OSError, ValueError) as e:
        return {"error": str(e)}


if __name__ == "__main__":
    server.run()
