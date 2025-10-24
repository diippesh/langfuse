from dotenv import load_dotenv
import os
import time
from langfuse import Langfuse
from openai import OpenAI

load_dotenv()

# Initialize clients
langfuse = Langfuse()
client = OpenAI()

def ask_gpt(prompt: str, user_id: str, session_id: str):
    model = "gpt-4o-mini"
    temperature = 0.7
    max_tokens = 50
    
    print(f"User: {user_id}, Session: {session_id}")
    print(f"Prompt: {prompt}")
    
    
    with langfuse.start_as_current_observation(
        as_type="generation",
        name="assignment-2-generation",
        model=model,
        input=prompt
    ) as generation:
        
        start_time = time.time()
        
        
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        latency = time.time() - start_time
        output = response.choices[0].message.content.strip()
        
        # Update generation with results and metadata
        generation.update(
            output=output,
            metadata={
                "assignment": "assignment-2",
                "user_id": user_id,
                "session_id": session_id,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "total_tokens": response.usage.total_tokens,
                "latency_seconds": round(latency, 3)
            },
            usage={
                "input": response.usage.prompt_tokens,
                "output": response.usage.completion_tokens,
                "total": response.usage.total_tokens
            }
        )
    
    print(f"Response: {output}")
    print(f"Tokens: {response.usage.total_tokens}")
    print("---")
    return output

if __name__ == "__main__":
    
    session_id = f"session_{int(time.time())}"
    
    ask_gpt("What is AI?", "user_001", session_id)
    time.sleep(1)
    ask_gpt("Explain machine learning.", "user_002", session_id)
    
    # Flush to send all data
    langfuse.flush()
    
