import json
import os
from google import genai
from google.genai import types
from config import GEMINI_API_KEY, MEMORY_FILE

client = genai.Client(api_key=GEMINI_API_KEY)

def load_memory() -> dict:
    """Loads what the agent has previously learned from its JSON storage."""
    if not os.path.exists(MEMORY_FILE):
        return {
            "version": 2,
            "learned_rules": [],
            "interaction_history": []
        }
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)

def save_memory(memory: dict):
    """Persists the updated agent memory back to the local file."""
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=4)

def delete_rule(index: int):
    """Deletes a specific rule by its index."""
    memory = load_memory()
    rules = memory.get("learned_rules", [])
    if 0 <= index < len(rules):
        rules.pop(index)
        memory["learned_rules"] = rules
        save_memory(memory)

def build_system_instruction(memory: dict) -> str:
    """Builds the system prompt including all learned rules."""
    instruction = (
        "You are JaysAI, an autonomous, self-improving AI assistant. "
        "You remember past feedback and strictly follow all learned rules below.\n"
    )
    rules = memory.get("learned_rules", [])
    if rules:
        instruction += "\n### MANDATORY LEARNED RULES:\n"
        for i, rule in enumerate(rules, 1):
            instruction += f"{i}. {rule}\n"
    return instruction

def stream_agent_task(task: str, chat_history: list, model_name: str = "gemini-2.5-flash", temperature: float = 0.7):
    """Streams a response word-by-word while remembering the current conversation."""
    memory = load_memory()
    system_instruction = build_system_instruction(memory)

    # Format recent chat history so the AI remembers the ongoing conversation
    formatted_contents = []
    for msg in chat_history[-10:]:  # Keep last 10 messages for context
        role = "user" if msg["role"] == "user" else "model"
        formatted_contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])])
        )
    
    # Add the newest user message
    formatted_contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=task)])
    )

    response_stream = client.models.generate_content_stream(
        model=model_name,
        contents=formatted_contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature
        )
    )

    full_reply = ""
    for chunk in response_stream:
        if chunk.text:
            full_reply += chunk.text
            yield chunk.text

    # Save interaction log
    memory["interaction_history"].append({"task": task, "response": full_reply})
    save_memory(memory)

def process_feedback(task: str, response: str, feedback: str) -> str:
    """
    Meta-learning loop: Reviews existing rules alongside new feedback,
    resolving contradictions and outputting a clean, updated rule list.
    """
    memory = load_memory()
    existing_rules = memory.get("learned_rules", [])

    analysis_prompt = f"""
    You are the meta-learning brain for an autonomous AI.
    
    CURRENT LEARNED RULES:
    {json.dumps(existing_rules, indent=2)}
    
    LAST TASK: "{task}"
    AI RESPONSE: "{response}"
    USER FEEDBACK: "{feedback}"
    
    Your job:
    1. Extract a clear, permanent behavioral rule from the user's feedback.
    2. Merge it with the CURRENT LEARNED RULES.
    3. If the new feedback contradicts or updates an older rule, replace or refine the old rule so there are no conflicts.
    4. Keep rules concise, actionable, and written as direct commands (e.g., "Never use emojis.").
    
    Return ONLY a valid JSON array of strings representing the updated list of rules. Do not include markdown formatting or extra text.
    """

    meta_response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=analysis_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2
        )
    )

    try:
        updated_rules = json.loads(meta_response.text.strip())
        if isinstance(updated_rules, list):
            memory["learned_rules"] = updated_rules
            save_memory(memory)
            return "Updated rulebook successfully!"
    except Exception:
        pass

    return "Could not parse rule update."
