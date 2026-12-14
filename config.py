import os
from dotenv import load_dotenv

load_dotenv()

# Securely fetch the API key from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MEMORY_FILE = "agent_memory.json"

if not GEMINI_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY. Please add it to your local environment or .env file.")
