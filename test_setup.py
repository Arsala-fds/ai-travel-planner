from dotenv import load_dotenv
import os

load_dotenv()

print("Checking API keys...\n")
keys = ["GROQ_API_KEY", "TAVILY_API_KEY", "AVIATIONSTACK_API_KEY"]

all_good = True
for key in keys:
    val = os.getenv(key)
    if val and len(val) > 10:
        print(f"  {key}: OK")
    else:
        print(f"  {key}: MISSING — check your .env file")
        all_good = False

print()
if all_good:
    print("All keys found. Phase 1 complete — ready for Phase 2!")
else:
    print("Fix the missing keys above before continuing.")