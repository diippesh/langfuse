from langfuse import observe, get_client
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Langfuse and OpenAI clients
langfuse = get_client()
client = OpenAI()

# Instrumented function for the chatbot call
@observe(name="chatbot_request")
def ask_gpt(prompt: str):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=50  # Limit token size
    )

    output = response.choices[0].message.content.strip()

    print("\n--- Chatbot Response ---")
    print(output)

    return output

if __name__ == "__main__":
    
    ask_gpt("What is Langfuse in one sentence?")
    ask_gpt("Explain observability in AI systems briefly.")

    
    langfuse.flush()
