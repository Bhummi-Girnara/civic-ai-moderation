import os
from dotenv import load_dotenv
from ai.civic_moderator import CivicModerator

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

moderator = CivicModerator(
    api_key=api_key,
    system_prompt="You moderate civic issue reports. Output only JSON."
)

samples = [
    "Street light not working near TCET gate since 2 days",
    "hi",
    "Fix it!!!!",
    "Earn money fast join telegram http://bit.ly/xyz",
    "You idiots are useless fix the road now!!!"
]

for msg in samples:
    result = moderator.moderate(msg)
    print("\nREPORT:", msg)
    print("OUTPUT:", result)
