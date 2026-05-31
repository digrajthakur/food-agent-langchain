import streamlit as st
from main import run_agent

st.set_page_config(
    page_title="Food Agent"
)

st.title("🍔 Delicious Food Agent")

question = st.text_input(
    "Ask anything..."
)

if st.button("Submit"):

    if question:

        with st.spinner(
            "Thinking..."
        ):
            result = run_agent(
                question
            )

        st.success(result)