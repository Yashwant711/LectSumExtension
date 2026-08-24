from dotenv import load_dotenv
load_dotenv()

import os
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY", "").strip())

models = client.models.list()

print("\nModels available to your API key:\n")

for model in models.data:
    print(model.id)