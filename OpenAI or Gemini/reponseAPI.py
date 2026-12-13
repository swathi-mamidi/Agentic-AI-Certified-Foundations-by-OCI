"""
Lesson: Your First Responses API Call
============================================
This is the simplest possible call to the OpenAI Responses API.
No messages array, no role - just pass a string and get a response.

Before Running:
pip install openai
"""

import os 
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(r"D:\LangChain\OpenAI or Gemini\api_key.api")# expects GEMINI_API_KEY (or GOOGLE_API_KEY) in your .env

#from openai import OpenAI

#create a client - it reads OpenAI_API_KEY from your environment automatically
client = genai.Client()

MODEL = "gemini-3.5-flash-lite"

#--------------------------------------------
# The simplest Responses API call
#--------------------------------------------
response = client.models.generate_content(
    model = MODEL, #Which model to use
    contents=  "Explain what an AI agent is in one paragraph."#Just a string
)

#.text is a handy shortcut to get the text response
print("="*60)
print("RESPONSE:")
print("="*60)
print(response.text)
print()

#-----------------------------------------------
#You can also pass messages(like Chat Completions)
#------------------------------------------------
response2 = client.models.generate_content(
    model=MODEL,
    contents=[
        {"role": "user", "parts": [{"text": "What is the difference between an agent and a chatbot?"}]}
    ],
    config=types.GenerateContentConfig(
        system_instruction="You are a helpful teacher who explains things simply."  # System prompt
    ),
)

print("=" * 60)
print("RESPONSE WITH INSTRUCTIONS:")
print("=" * 60)
print(response2.text)

#Turn 1: Ask a Question
chat = client.chats.create(model=MODEL)
resp1 = chat.send_message("Hi! My name is Alice, I'm an engineer who loves hiking.")


#Turn 2: Ask about what you said (the API remembers!)
resp2 = chat.send_message("What is my name and what do I do for work?")

print(f"Assistant: {resp2.text}")

#Basic web search - one line to enable!
print("--Example 1: Current Events -----")
search_tool = types.Tool(google_search=types.GoogleSearch())
search_config = types.GenerateContentConfig(tools=[search_tool])

print("----- Example 1: Current Events -----")
response3 = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="What are the latest developments in AI this week?",
    config=search_config,
)
print(response3.text)

#The model decides when to search(won't search if it can answer from knowledge)

print("------Example 2: Factual Question (might not search) ---")
response4 = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="What is the capital of Telangana?",
    config=search_config,
)

print(response4.text)