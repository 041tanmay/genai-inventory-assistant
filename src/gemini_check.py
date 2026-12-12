import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY was not found. Check the .env file "
        "in the project root."
    )

model = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    api_key=api_key,
    temperature=0,
)

response = model.invoke(
    "Reply with exactly this sentence: Gemini connection works."
)

print(response.content)