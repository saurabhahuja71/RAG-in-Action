"""Directly query the Day 3 MCP weather server without using Ollama."""

import argparse
import asyncio
import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient


BASE_DIR = Path(__file__).parent


def display_tool_result(result) -> str:
    """Convert MCP content blocks into readable terminal text."""
    if isinstance(result, list):
        text_blocks = [
            block.get("text", str(block))
            for block in result
            if isinstance(block, dict)
        ]
        if text_blocks:
            return "\n".join(text_blocks)
    return str(result)


def build_mcp_client() -> MultiServerMCPClient:
    """Configure mcp_server.py as a local stdio MCP server."""
    return MultiServerMCPClient(
        {
            "weather": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(BASE_DIR / "mcp_server.py")],
            }
        }
    )


async def query_weather(city: str) -> None:
    """Discover and directly invoke the MCP weather tool."""
    client = build_mcp_client()
    tools = await client.get_tools()
    print("MCP tools:", ", ".join(selected_tool.name for selected_tool in tools))

    weather_tool = next(
        selected_tool for selected_tool in tools if selected_tool.name == "get_weather"
    )
    result = await weather_tool.ainvoke({"city": city})
    print(f"Weather for {city}:")
    print(display_tool_result(result))


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the MCP weather tool")
    parser.add_argument("city", help="City name, for example Bengaluru")
    args = parser.parse_args()
    asyncio.run(query_weather(args.city))


if __name__ == "__main__":
    main()
