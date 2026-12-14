import json
import streamlit as st
from main import (
    stream_agent_task,
    process_feedback,
    load_memory,
    save_memory,
    delete_rule
)

st.set_page_config(page_title="JaysAI • Autonomous Agent", page_icon="⚡", layout="wide")

# --- CUSTOM MODERN STYLING ---
st.markdown("""
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4F8BF9, #9B51E0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .subtitle {
        color: #888888;
        font-size: 1rem;
        margin-bottom: 20px;
    }
    .rule-box {
        background-color: rgba(79, 139, 249, 0.08);
        border-left: 3px solid #4F8BF9;
        padding: 10px 12px;
        border-radius: 6px;
        font-size: 0.88rem;
        margin-bottom: 6px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_interaction" not in st.session_state:
    st.session_state.last_interaction = None

# --- SIDEBAR: Brain & Controls ---
with st.sidebar:
    st.header("🧠 JaysAI Brain")
    
    # Model & Creativity Settings
    with st.expander("⚙️ Model Settings", expanded=False):
        model_choice = st.selectbox(
            "Gemini Model",
            ["gemini-2.5-flash", "gemini-2.5-pro"],
            help="Flash is faster; Pro is better for complex coding and reasoning."
        )
        temp_choice = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.7, 0.1)

    st.divider()
    st.subheader("📌 Learned Rules")
    memory = load_memory()
    rules = memory.get("learned_rules", [])

    if not rules:
        st.info("No rules learned yet. Give feedback below or type `/teach [rule]` in chat!")
    else:
        for idx, rule in enumerate(rules):
            col1, col2 = st.columns([0.85, 0.15])
            with col1:
                st.markdown(f'<div class="rule-box"><b>#{idx+1}</b> {rule}</div>', unsafe_allow_html=True)
            with col2:
                if st.button("✕", key=f"del_{idx}", help="Delete this rule"):
                    delete_rule(idx)
                    st.rerun()

    st.divider()
    
    # Backup & Restore Memory (Crucial for cloud hosting!)
    st.subheader("💾 Memory Backup")
    st.download_button(
        label="⬇️ Download Brain (.json)",
        data=json.dumps(memory, indent=2),
        file_name="jaysai_memory.json",
        mime="application/json",
        use_container_width=True
    )
    uploaded_brain = st.file_uploader("⬆️ Restore Brain (.json)", type=["json"], label_visibility="collapsed")
    if uploaded_brain is not None:
        try:
            restored = json.load(uploaded_brain)
            if "learned_rules" in restored:
                save_memory(restored)
                st.success("Brain restored!")
                st.rerun()
        except Exception:
            st.error("Invalid memory file.")

    if st.button("🧹 Clear Chat Screen", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_interaction = None
        st.rerun()

# --- MAIN CHAT INTERFACE ---
st.markdown('<p class="main-title">⚡ JaysAI Autonomous Learner</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Chat normally, give feedback to evolve my behavior, or type <b>/teach your rule</b> to train me instantly.</p>', unsafe_allow_html=True)

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Ask JaysAI anything, or type '/teach [rule]'..."):
    # Shortcut: Direct teaching command
    if prompt.lower().startswith("/teach "):
        direct_rule = prompt[7:].strip()
        with st.spinner("Memorizing new rule..."):
            process_feedback("Direct user instruction", "N/A", direct_rule)
        st.toast(f"Learned: {direct_rule}", icon="🧠")
        st.rerun()

    # Normal chat flow
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            # Stream response in real time
            full_response = st.write_stream(
                stream_agent_task(
                    task=prompt,
                    chat_history=st.session_state.messages,
                    model_name=model_choice,
                    temperature=temp_choice
                )
            )
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            st.session_state.last_interaction = {"task": prompt, "response": full_response}
        except Exception as e:
            st.error(f"Error: {e}")

# --- FEEDBACK & SELF-CORRECTION PANEL ---
if st.session_state.last_interaction:
    with st.expander("💡 Correct or Teach JaysAI based on its last response", expanded=True):
        with st.form("feedback_form", clear_on_submit=True):
            feedback_text = st.text_input(
                "What should I do differently next time?",
                placeholder="e.g., Keep answers under 3 sentences, or Always include code examples"
            )
            submitted = st.form_submit_button("✨ Update AI Brain", type="primary")
            if submitted and feedback_text.strip():
                with st.spinner("Analyzing feedback and resolving rule conflicts..."):
                    process_feedback(
                        st.session_state.last_interaction["task"],
                        st.session_state.last_interaction["response"],
                        feedback_text
                    )
                st.success("Brain updated! Check the sidebar.")
                st.rerun()
