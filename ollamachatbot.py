import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM

# Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user's question."),
        ("user", "Question: {question}")
    ]
)

# Streamlit UI
st.set_page_config(page_title="My GPT", page_icon="🤖")

st.title("🤖 My GPT Chatbot")

input_text = st.text_input("What question do you have in mind?")

# Load Ollama model
llm = OllamaLLM(model="gemma2:2b")

# Output parser
output_parser = StrOutputParser()

# Create chain
chain = prompt | llm | output_parser

# Generate response only when input is provided
if input_text:
    with st.spinner("Thinking..."):
        response = chain.invoke({"question": input_text})

    st.write("### Response:")
    st.write(response)