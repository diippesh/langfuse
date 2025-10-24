from dotenv import load_dotenv
import time
from langfuse import Langfuse
from openai import OpenAI

load_dotenv()

# Initialize clients  
langfuse = Langfuse()
client = OpenAI()

def multi_turn_chat(user_id: str, session_id: str, conversations: list):
    """Handle multi-turn conversation for one user"""
    
    print(f"\nUser: {user_id} | Session: {session_id}")
    
    for turn_num, user_input in enumerate(conversations, 1):
        print(f"\nTurn {turn_num}: {user_input}")
        
        # Track each turn as a generation
        with langfuse.start_as_current_observation(
            as_type="generation",
            name=f"chat-turn-{turn_num}",
            model="gpt-4o-mini",
            input=user_input
        ) as generation:
            
            # Call OpenAI
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": user_input}],
                max_tokens=50
            )
            
            bot_response = response.choices[0].message.content.strip()
            
            # Update with metadata
            generation.update(
                output=bot_response,
                metadata={
                    "assignment": "assignment-3",
                    "user_id": user_id,
                    "session_id": session_id,
                    "turn_number": turn_num
                }
            )
            
            print(f"Bot: {bot_response}")
        
        time.sleep(1)  

if __name__ == "__main__":
    
    users_conversations = [
        {
            "user_id": "A",
            "session_id": "session_1",
            "turns": [
                "What is AI?",
                "How does machine learning work?",
                "Thanks for explaining!"
            ]
        },
        {
            "user_id": "B", 
            "session_id": "session_2",
            "turns": [
                "I need help with coding.",
                "What's the best programming language?",
                "How long to learn Python?"
            ]
        }
    ]
    
    # Process each user's conversation
    for user_conv in users_conversations:
        multi_turn_chat(
            user_conv["user_id"],
            user_conv["session_id"], 
            user_conv["turns"]
        )
        print("---")
    
    # Send to Langfuse
    langfuse.flush()
   