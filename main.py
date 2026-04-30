import streamlit as st
from model import load_model, run_model, context_limit

st.set_page_config(
    page_title="Empathetic Assistant",
    page_icon="❄️")

st.title("❄️ Empathetic Assistant")

with st.expander("Settings", icon=':material/settings:'):
    version_options = ["Empathetic (Fine-tuned DistilGPT2)", "Original DistilGPT2"]
    version = st.selectbox("Select model version", version_options, index=0, key='version')

st.markdown("> This app features a fine-tuned version of `DistilGPT2` on `Estwld/empathetic_dialogues_llm` dataset.\n" "> Since it is a very small model, don't expect it to be too intelligent.")



if not 'messages' in st.session_state:
    st.session_state['messages'] = []

if len(st.session_state['messages'])==0:
    st.markdown('\n')
else:
    for message in st.session_state['messages']:
        with st.chat_message(message['role']):
            st.markdown(message['content'])

content = st.chat_input("Hello! How can I assist you today?")

if content:
    content = content.strip()

model = None
tokenizer = None

if content:
    st.session_state['messages'].append({
        'role': 'user',
        'content': content
    })

    st.chat_message("user").markdown(content)

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            if model is None or tokenizer is None:
                model, tokenizer = load_model(st.session_state['version'])

            response, was_truncated = run_model(model, tokenizer, st.session_state['messages'])
            st.session_state['messages'].append({
                'role': 'assistant',
                'content': response
            })

            st.markdown(response)
            if was_truncated:
                st.markdown("**...**", help="The response was truncated to keep context intact for a little longer.")


if not 'context_window' in st.session_state:
    st.session_state['context_window'] = 0.0

st.progress(st.session_state['context_window'], text=f"📊 Context window usage: **{st.session_state['context_window']:.2%}** (max 1024 tokens in window)")