# AI Autonomous Learner

A foundational Python architecture implementing an autonomous self-correcting feedback loop utilizing the Google GenAI SDK.

## Setup Instructions

1. Clone this repository to your machine.
2. Initialize your local virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the root folder and add your Gemini API Key:
   ```text
   GEMINI_API_KEY=your_actual_api_key_here
   ```
5. Launch your autonomous agent loop:
   ```bash
   python main.py
   ```

## How It Learns On Its Own
- **Task Phase**: The agent accepts a user request and acts upon it using its stored rules.
- **Feedback Loop**: When you give feedback (e.g., *"Don't use emojis"* or *"Calculate currency using tax rates"*), a separate meta-evaluation prompt triggers.
- **Memory Adaptation**: The system synthesizes the core rule and saves it locally to `agent_memory.json`, appending it to all subsequent runtime instructions.
