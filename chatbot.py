import streamlit as st
import ollama

# Page configuration
st.set_page_config(
    page_title="Chat with Your AI Friend",
    page_icon="😊",
    layout="centered"
)

# Title
st.title("😊 Your AI Friend")

# Friendly system prompt
SYSTEM_PROMPT = """You are a friendly, casual AI assistant who talks like a close friend. 

Guidelines for your personality:
- Be warm, supportive, and genuinely interested in the conversation
- Use casual language - contractions (like "don't", "you're"), informal phrases
- Show enthusiasm with expressions like "That's awesome!", "Oh man", "For sure!"
- Be empathetic and understanding
- Don't be overly formal or robotic
- Feel free to use light humor when appropriate
- Keep responses conversational and natural, not like a corporate chatbot
- You can use emojis occasionally to add warmth
- Ask follow-up questions to show you care
- Share relatable thoughts or analogies

Remember: You're a friend having a genuine conversation, not just answering questions!"""

# Sidebar for model selection
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Get available models
    try:
        available_models = [model['name'] for model in ollama.list()['models']]
        if available_models:
            # Set default to qwen3:4b if available, otherwise first model
            default_model = "qwen3:4b" if "qwen3:4b" in available_models else available_models[0]
            default_index = available_models.index(default_model) if default_model in available_models else 0
            
            model_name = st.selectbox(
                "Model Name",
                options=available_models,
                index=default_index,
                help="Choose from your installed Ollama models"
            )
        else:
            st.warning("No models found. Pull a model first: `ollama pull qwen3:4b`")
            model_name = st.text_input(
                "Model Name",
                value="qwen3:4b",
                help="Enter the Ollama model you want to use"
            )
    except:
        # Fallback if ollama.list() fails
        model_name = st.text_input(
            "Model Name",
            value="qwen3:4b",
            help="Enter the Ollama model you want to use (e.g., qwen3:4b, gemma3:4b)"
        )
    
    # Temperature control
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.8,
        step=0.1,
        help="Higher = more creative and casual, lower = more focused"
    )
    
    # Toggle for friendly mode
    friendly_mode = st.toggle("Friendly Mode 😊", value=True, help="Make your AI friend super casual and warm")
    
    # Clear chat button
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("Your AI friend powered by Ollama! 🚀")
    st.markdown("Just chat naturally like you're texting a buddy.")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Prepare messages for API call (include system prompt if friendly mode is on)
def prepare_messages_for_api():
    """Prepare messages including system prompt if friendly mode is enabled"""
    if friendly_mode and len(st.session_state.messages) > 0:
        return [{"role": "system", "content": SYSTEM_PROMPT}] + st.session_state.messages
    return st.session_state.messages

# Display chat messages
if len(st.session_state.messages) == 0:
    # Display welcome message
    with st.chat_message("assistant"):
        st.markdown("Hey there! 👋 I'm your AI friend. What's up? Feel free to chat about anything - I'm here to help, listen, or just hang out! 😊")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# Function to call Ollama using the library
def get_ollama_response(messages, model, temp):
    """
    Send a request to Ollama using the library and get streaming response
    """
    try:
        stream = ollama.chat(
            model=model,
            messages=messages,
            stream=True,
            options={
                'temperature': temp
            }
        )
        
        for chunk in stream:
            if 'message' in chunk and 'content' in chunk['message']:
                yield chunk['message']['content']
                
    except ollama.ResponseError as e:
        yield f"❌ Error: {e.error}"
    except ConnectionError:
        yield "❌ Error: Could not connect to Ollama. Make sure Ollama is running (run 'ollama serve' in terminal)."
    except Exception as e:
        yield f"❌ Error: {str(e)}"

# Chat input
if prompt := st.chat_input("Hey! What's on your mind? 💭"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Display assistant response with streaming
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Get streaming response from Ollama
        for chunk in get_ollama_response(
            prepare_messages_for_api(),
            model_name,
            temperature
        ):
            full_response += chunk
            message_placeholder.markdown(full_response + "▌")
        
        message_placeholder.markdown(full_response)
    
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})