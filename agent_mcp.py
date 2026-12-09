"""Day 3 agent combining HR RAG tools with an MCP weather tool."""

import asyncio
from pathlib import Path
import sys

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama

from rag import retrieve_leave_policy
from rag_pdf import retrieve_expense_policy


BASE_DIR = Path(__file__).parent


def display_tool_result(result) -> str:
    """Convert MCP content blocks into readable text for the model and user."""
    if isinstance(result, list):
        text_blocks = [
            block.get("text", str(block))
            for block in result
            if isinstance(block, dict)
        ]
        if text_blocks:
            return "\n".join(text_blocks)
    return str(result)

llm = ChatOllama(
    model="qwen3:8b",
    temperature=0,
    base_url="http://127.0.0.1:11435",
    client_kwargs={"trust_env": False},
)


@tool
def get_leave_policy(question: str) -> str:
    """Search the HR leave policy for an employee question."""
    return retrieve_leave_policy(question)


@tool
def get_travel_expense_policy(question: str) -> str:
    """Search the employee travel and expense policy PDF."""
    return retrieve_expense_policy(question)


def build_mcp_client() -> MultiServerMCPClient:
    """Configure the local MCP server over stdio."""
    return MultiServerMCPClient(
        {
            "weather": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-u", str(BASE_DIR / "mcp_server.py")],
            }
        }
    )


async def ask_agent(question: str, messages: list, tools: list) -> str:
    """Run the model/tool/final-answer loop for one employee question."""
    llm_with_tools = llm.bind_tools(tools)
    messages.append(HumanMessage(content=question))
    response = await llm_with_tools.ainvoke(messages)
    print(response)
    messages.append(response)

    if not response.tool_calls:
        print("\nHR Assistant", response.content)
        return response.content

    tool_dictionary = {selected_tool.name: selected_tool for selected_tool in tools}
    for tool_call in response.tool_calls:
        selected_tool = tool_dictionary[tool_call["name"]]
        print("tool name", tool_call["name"])
        print("tool args", tool_call["args"])
        tool_result = display_tool_result(
            await selected_tool.ainvoke(tool_call["args"])
        )
        print("tool result", tool_result)
        messages.append(
            ToolMessage(content=str(tool_result), tool_call_id=tool_call["id"])
        )

    final_response = await llm_with_tools.ainvoke(messages)
    print("\nHR Assistant", final_response.content)
    messages.append(final_response)
    return final_response.content


async def main() -> None:
    """Run the interactive Day 3 MCP assistant."""
    client = build_mcp_client()
    mcp_tools = await client.get_tools()
    tools = [get_leave_policy, get_travel_expense_policy, *mcp_tools]
    messages = [
        SystemMessage(
            content=(
                "You are an HR assistant for ABC Technologies. Use "
                "get_leave_policy for leave questions, "
                "get_travel_expense_policy for travel and expense questions, "
                "and get_weather for current weather questions. Do not invent "
                "HR policy information."
            )
        )
    ]

    print("Loaded tools:", ", ".join(selected_tool.name for selected_tool in tools))
    while True:
        question = input("\nEmployee:").strip()
        if question.lower() in {"exit", "bye", "quit"}:
            print("HR Assistant: Goodbye")
            break
        if question:
            await ask_agent(question, messages, tools)


if __name__ == "__main__":
    asyncio.run(main())
