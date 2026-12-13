"""
==========================================================
MCP + LangChain Agent — Before & After Comparison
==========================================================
This is the SAME agent as first_agent.py, but instead of
defining tools locally with @tool, it discovers them from
an MCP server at runtime.

THE KEY DIFFERENCE:
  ┌─────────────────────────────────────────────────┐
  │  BEFORE (first_agent.py):                    │
  │    Tools are hardcoded in the agent's code.     │
  │    Every agent must redefine the same tools.    │
  │    Changing a tool = changing every agent.       │
  │                                                 │
  │  AFTER (this file):                             │
  │    Tools live on an MCP server.                 │
  │    Any agent can discover & use them.           │
  │    Changing a tool = update one server.          │
  │    Tools are reusable across Claude, ChatGPT,   │
  │    Cursor, VS Code, and your own agents.        │
  └─────────────────────────────────────────────────┘

Prerequisites:
  pip install langchain langchain-openai langgraph
  pip install langchain-mcp-adapters mcp python-dotenv

Setup:
  Create a .env file with: OPENAI_API_KEY=sk-your-key-here

  Make sure mcp_math_server.py is in the same directory.

Usage:
  python first_agent_with_mcp.py
==========================================================
"""
import os
import sys
import asyncio
import warnings
from pathlib import Path
 
from dotenv import load_dotenv
 
warnings.filterwarnings("ignore", category=UserWarning)
 
script_dir = Path(__file__).resolve().parent
for env_name in (".env", "api_key.env"):
    load_dotenv(dotenv_path=script_dir / env_name)
 
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_mcp_adapters.client import MultiServerMCPClient
 
# ---------------------------------------------------------
# STEP 1: Models (primary + fallback)
# ---------------------------------------------------------
# NOTE: no leading space after the colon in the model string.
# Fallback is done with middleware, because primary.with_fallbacks(...)
# has no bind_tools() and breaks create_agent.
primary = init_chat_model("google_genai:gemini-3.5-flash-lite", max_retries=3, timeout=60)
backup = init_chat_model("google_genai:gemini-3.5-flash", max_retries=3, timeout=60)
 
 
def get_text(content) -> str:
    """Gemini returns a list of content blocks; join just the text parts."""
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "")
        for b in content
        if isinstance(b, dict) and b.get("type") == "text"
    )
 
 
async def invoke_with_retry(agent, question: str, attempts: int = 5):
    """Retry on 503 / overload errors with exponential backoff."""
    for i in range(attempts):
        try:
            return await agent.ainvoke({"messages": [("user", question)]})
        except Exception as e:
            busy = "503" in str(e) or "UNAVAILABLE" in str(e)
            if busy and i < attempts - 1:
                wait = 3 * 2 ** i  # 3s, 6s, 12s, 24s
                print(f"⚠️  Model busy, retrying in {wait}s...")
                await asyncio.sleep(wait)
            else:
                raise
 
 
async def main():
    # -----------------------------------------------------
    # STEP 2: Connect to the MCP server and discover tools
    # -----------------------------------------------------
    server_path = str(script_dir / "mcp_math_server.py")
    client = MultiServerMCPClient(
        {
            "math": {
                "command": sys.executable,  # use the venv's python
                "args": [server_path],
                "transport": "stdio",
            },
        }
    )
 
    tools = await client.get_tools()
 
    print("=" * 55)
    print("  🔌 MCP Agent — Tools discovered from MCP Server")
    print("=" * 55)
    print(f"\n📋 Found {len(tools)} tools from MCP server:\n")
    for t in tools:
        print(f"  🔧 {t.name}: {t.description[:60]}...")
    print()
 
    # -----------------------------------------------------
    # STEP 3: Create the agent
    # -----------------------------------------------------
    agent = create_agent(
        primary,
        tools=tools,
        middleware=[ModelFallbackMiddleware(backup)],
    )
 
    # -----------------------------------------------------
    # STEP 4: Run the agent
    # -----------------------------------------------------
    async def run_agent(question: str):
        print(f"🧑 User: {question}")
        print("-" * 50)
 
        try:
            result = await invoke_with_retry(agent, question)
        except Exception as e:
            print(f"❌ Failed: {str(e)[:200]}")
            print("=" * 55 + "\n")
            return
 
        for msg in result["messages"]:
            if msg.type == "human":
                continue
            elif msg.type == "ai":
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"🤖 Agent thinks → calling: {tc['name']}({tc['args']})")
                else:
                    text = get_text(msg.content)
                    if text:
                        print(f"🤖 Agent answer: {text}")
            elif msg.type == "tool":
                print(f"🔧 Tool result: {get_text(msg.content)}")
 
        print("=" * 55 + "\n")
 
    await run_agent("What is 42 + 58?")
    await run_agent("What is 15 multiplied by 8, then divided by 3?")
    await run_agent(
        "I have a rectangle with width 12 and height 7. "
        "What is its area, and what is the square root of that area?"
    )
    await run_agent("What is 100 divided by 0?")
 
    print("✅ MCP Agent demo complete!")
 
 
if __name__ == "__main__":
    asyncio.run(main())