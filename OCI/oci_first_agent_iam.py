# import os
# from pathlib import Path

# import httpx
# from dotenv import load_dotenv
# from openai import OpenAI
# from oci_genai_auth import OciSessionAuth

# # ── 1. Configuration ──────────────────────────────────────────
# load_dotenv(Path(__file__).resolve().parent / ".env")

# OCI_REGION = os.getenv("REGION", "ap-hyderabad-1")
# OCI_BASE_URL = (
#     f"https://inference.generativeai.{OCI_REGION}"
#     f".oci.oraclecloud.com/openai/v1"
# )
# MODEL = os.getenv("MODEL_ID", "openai.gpt-oss-120b")
# OCI_PROJECT_ID = os.getenv("PROJECT_ID")

# # ── 2. Create the client (signs requests with your OCI login) ─
# client = OpenAI(
#     base_url=OCI_BASE_URL,
#     api_key="not-used",
#     project=OCI_PROJECT_ID,
#     http_client=httpx.Client(auth=OciSessionAuth(profile_name="DEFAULT")),
# )

# # ── 3. Call the Responses API ─────────────────────────────────
# response = client.responses.create(
#     model=MODEL,
#     input="Explain what an AI agent is in one paragraph.",
# )
# print(f"Response:\n{response.output_text}\n")
# -------------------------------------------------------------------------------------------
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")

OCI_REGION = os.getenv("REGION", "ap-hyderabad-1")
OCI_BASE_URL = (
    f"https://inference.generativeai.{OCI_REGION}"
    f".oci.oraclecloud.com/openai/v1"
)
MODEL = os.getenv("MODEL_ID", "openai.gpt-oss-120b")
OCI_PROJECT_ID = os.getenv("PROJECT_ID")

client = OpenAI(
    api_key=os.getenv("OCI_GENAI_API_KEY"),
    base_url=OCI_BASE_URL,
    default_headers={"OpenAI-Project": OCI_PROJECT_ID},
)

response = client.responses.create(
    model=MODEL,
    input="Explain what an AI agent is in one paragraph.",
)
print(f"Response:\n{response.output_text}\n")