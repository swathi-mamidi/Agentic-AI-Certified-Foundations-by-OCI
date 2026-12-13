from google.adk.agents import Agent

def get_weather(city: str) -> dict:
    """Returns the current weather for a city.

    Args:
        city: Name of the city, e.g. "Hyderabad".
    """
    # Dummy data - replace with a real weather API later
    return {"status": "success", "city": city, "report": f"It is 32°C and sunny in {city}."}

def add_numbers(a: float, b: float) -> dict:
    """Adds two numbers.

    Args:
        a: First number.
        b: Second number.
    """
    return {"status": "success", "result": a + b}

root_agent = Agent(
    name="first_agent",
    model="gemini-2.5-flash",   # use a model your key has quota for
    description="A helpful assistant that can check weather and do math.",
    instruction=(
        "You are a helpful assistant. Use get_weather for weather questions "
        "and add_numbers for addition. Answer simply."
    ),
    tools=[get_weather, add_numbers],
)

import os
import asyncio
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Load the key from your custom file; ADK expects GOOGLE_API_KEY
load_dotenv("api_key.api")
if "GOOGLE_API_KEY" not in os.environ and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

async def main():
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="demo", user_id="u1", session_id="s1"
    )
    runner = Runner(
        agent=root_agent, app_name="demo", session_service=session_service
    )

    questions = [
        "What's the weather in Hyderabad?",
        "What is 12.5 plus 7.5?",
    ]

    for q in questions:
        print(f"\nUser: {q}")
        message = types.Content(role="user", parts=[types.Part(text=q)])
        async for event in runner.run_async(
            user_id="u1", session_id="s1", new_message=message
        ):
            if event.is_final_response():
                print("Agent:", event.content.parts[0].text)

if __name__ == "__main__":
    asyncio.run(main())