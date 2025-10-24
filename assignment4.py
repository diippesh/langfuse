from dotenv import load_dotenv
import time
from langfuse import Langfuse
from openai import OpenAI

load_dotenv()

# Initialize clients
langfuse = Langfuse()
client = OpenAI()

# Threshold in seconds for latency alert
LATENCY_THRESHOLD = 3.0  

def monitored_call(prompt: str, simulate: str = "normal"):
    """
    Perform an OpenAI API call with monitoring via Langfuse.
    simulate: Normal, slow and error 
    """
    # Determine model and simulate conditions
    start_time = time.time()
    model = "gpt-4o-mini"
    if simulate == "slow":
        time.sleep(LATENCY_THRESHOLD + 3)  # Force slow call
    elif simulate == "error":
        model = "invalid-model"  # Force an API failure
    

    with langfuse.start_as_current_observation(
        as_type="generation",
        name="monitored-call",
        model=model,
        input=prompt
    ) as obs:
        try:
            # OpenAI API call
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=50
            )
            
            latency = time.time() - start_time
            output = response.choices[0].message.content.strip()
            level = "WARNING" if latency > LATENCY_THRESHOLD else "INFO"

            # Update observation with success data
            obs.update(
                output=output,
                level=level,
                metadata={
                    "latency_seconds": round(latency, 3),
                    "status": "success"
                }
            )

            print(f"Response: {output}")
            print(f"Latency: {latency:.2f}s")
            if level == "WARNING":
                print("ALERT: Slow call!")

        except Exception as e:
            latency = time.time() - start_time

            # Update observation with error data
            obs.update(
                level="ERROR",
                status_message=str(e),
                metadata={
                    "latency_seconds": round(latency, 3),
                    "status": "error",
                    "error_type": type(e).__name__
                }
            )
            print(f"ERROR: {type(e).__name__}: {e}")

if __name__ == "__main__":
    # Test cases for all scenarios
    test_cases = [
        ("What is AI?", "normal"),
        ("Explain ML.", "slow"),
        ("This will fail.", "error"),
        ("Another test.", "normal")
    ]

    print("Assignment 4: Latency and Error Monitoring\n")

    for prompt, scenario in test_cases:
        monitored_call(prompt, scenario)
        time.sleep(1)  # Small delay between calls

    # Send data to Langfuse
    langfuse.flush()
    
