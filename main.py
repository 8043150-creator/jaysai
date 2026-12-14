import json
import os
from google import genai
from google.genai import types
from config import GEMINI_API_KEY, MEMORY_FILE

# Initialize the official Gemini Client
client = genai.Client(api_key=GEMINI_API_KEY)

def load_memory() -> dict:
    """Loads what the agent has previously learned from its JSON storage."""
    if not os.path.exists(MEMORY_FILE):
        return {
            "version": 1,
            "learned_rules": [],
            "interaction_history": []
        }
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)

def save_memory(memory: dict):
    """Persists the updated agent memory back to the local file."""
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=4)

def run_agent_task(task: str) -> str:
    """Executes a task by feeding the agent its current learned rules alongside the prompt."""
    memory = load_memory()
    
    # Formulate system instructions that bake in past learnings
    system_instruction = (
        "You are an autonomous AI that adapts based on user feedback. "
        "Strictly adhere to these rules you have learned from your past experiences:\n"
    )
    for rule in memory.get("learned_rules", []):
        system_instruction += f"- {rule}\n"

    print("\n[Brain Setup] System Instruction Active:")
    print(system_instruction)

    # Call Gemini using the official structural syntax
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=task,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.7
        )
    )
    
    # Track interaction for evaluation loops
    memory["interaction_history"].append({"task": task, "response": response.text})
    save_memory(memory)
    
    return response.text

def process_feedback(task: str, response: str, feedback: str):
    """
    Triggers an autonomous meta-review loop. 
    The AI reflects on its mistakes and updates its permanent memory rules.
    """
    print("\n[Meta-Review] AI is analyzing your feedback to optimize its performance...")
    
    analysis_prompt = f"""
    You are the meta-learning system for an autonomous AI. 
    The AI was given this task: "{task}"
    It generated this response: "{response}"
    The user provided this corrective feedback: "{feedback}"
    
    Analyze the mistake. Extract exactly one concise, permanent behavioral rule or core fact 
    the AI must memorize to prevent making this mistake or violating this preference again.
    Output ONLY the exact text of the rule. Do not add conversational intro text.
    """

    meta_response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=analysis_prompt
    )
    
    new_rule = meta_response.text.strip()
    
    # Save the new rule to the permanent memory layer
    memory = load_memory()
    if new_rule and new_rule not in memory["learned_rules"]:
        memory["learned_rules"].append(new_rule)
        save_memory(memory)
        print(f"✨ [Success] AI autonomously added a new rule to its memory: '{new_rule}'")
    else:
        print("💡 [Info] Review complete. No new rules needed.")

# Main Interactive Loop
if __name__ == "__main__":
    print("=== AI Autonomous Learning Agent Initialized ===")
    
    while True:
        user_task = input("\nGive the AI a task (or type 'exit'): ")
        if user_task.lower() == 'exit':
            break
            
        ai_output = run_agent_task(user_task)
        print(f"\nAI Response:\n{ai_output}")
        
        user_feedback = input("\nProvide feedback to teach the AI (or press Enter to skip): ")
        if user_feedback.strip():
            process_feedback(user_task, ai_output, user_feedback)
