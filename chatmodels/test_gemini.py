
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Google API Key not found!")

print("Initializing Gemini...")

client = genai.Client(api_key=api_key)

print("Sending request...")

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain Generative AI in one sentence."
)

print("\nGemini Response:")
print(response.text)
