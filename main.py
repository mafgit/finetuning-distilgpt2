import streamlit as st
from model import load_model, run_model

st.set_page_config(
    page_title="Empathetic Assistant",
    page_icon="❄️")

st.title("❄️ Empathetic Assistant")

with st.expander("Settings"):
    version_options = ["Empathetic (Fine-tuned DistilGPT2)", "Original DistilGPT2"]
    version = st.selectbox("Select model version", version_options, index=0, key='version')

st.markdown("> This app features a fine-tuned version of `DistilGPT2` on `Estwld/empathetic_dialogues_llm` dataset.\n" "> Since it is a very small model, don't expect it to be too intelligent.")



if not 'messages' in st.session_state:
    st.session_state['messages'] = []

for message in st.session_state['messages']:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

content = st.chat_input("Hello! How can I assist you today?")

if content:
    content = content.strip()

model = None
if content:
    st.session_state['messages'].append({
        'role': 'user',
        'content': content
    })

    st.chat_message("user").markdown(content)

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            if model is None:
                model = load_model(st.session_state['version'])

            response = run_model(model, st.session_state['messages'])
            st.session_state['messages'].append({
                'role': 'assistant',
                'content': response
            })

            st.markdown(response)
        
