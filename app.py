
import streamlit as st
from chatbot import ChatBot

# Page configuration
st.set_page_config(
    page_title="Nova AI Chat Assistant",
    page_icon="🤖",
    layout="centered"
)

# Application title
st.title("🤖 Nova - AI Chat Assistant")

st.caption(
    "An AI chatbot developed using Python, NLP and Machine Learning"
)

# Sidebar
with st.sidebar:

    st.header("About Nova")

    st.write(
        "Nova is an AI chat assistant that understands "
        "user questions using Natural Language Processing."
    )

    st.markdown("### Try asking:")

    st.write("- Hello")
    st.write("- What is NLP?")
    st.write("- Explain Python")
    st.write("- What is machine learning?")
    st.write("- Explain this project")

    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.session_state.bot = ChatBot()
        st.rerun()


# Initialize chatbot
if "bot" not in st.session_state:
    try:
        st.session_state.bot = ChatBot()

    except FileNotFoundError as error:
        st.error(str(error))
        st.info(
            "Please run python train_model.py first."
        )
        st.stop()


# Initialize chat history
if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I'm Nova. How can I help you?"
        }
    ]


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
prompt = st.chat_input("Type your message here...")


if prompt:

    # Display user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate chatbot response
    response = st.session_state.bot.get_response(prompt)

    # Display assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )

    with st.chat_message("assistant"):
        st.markdown(response)
