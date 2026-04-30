
from transformers import pipeline
import streamlit as st
from typing import List, Dict
    
# model = AutoModelForCausalLM.from_pretrained(path)
# tokenizer = AutoTokenizer.from_pretrained(path)

@st.cache_resource(show_spinner=False)
def load_model(version: str):
    if version == 'Empathetic (Fine-tuned DistilGPT2)':
        path = 'mafgit/empathetic-distilgpt2'
    else:
        path = 'distilbert/distilgpt2'

    with st.spinner(f"Loading {path}..."):
        pipe = pipeline('text-generation', model=path, tokenizer=path)
        pipe.model.model.

    return pipe


def format_conversation(messages: List[Dict]) -> str:
    text = ''

    for msg in messages:
        if msg['role'] == 'user':
            text += f'User: {msg["content"]}\n'
        else:
            # if msg['role'] == 'assistant':
            text += f'Assistant: {msg["content"]}'
            text += '<|endoftext|>\n'
        
        
    text += '\nAssistant: '
    return text


def run_model(model, messages: List[Dict]):
    formatted = format_conversation(messages)
    output  = model(formatted, max_length=512, max_new_tokens=512, truncation=True, num_return_sequences=1)
    text = output[0]['generated_text']
    print('TTT'+text)
    # 'User: ' + len(messages[-1]['content']) + '\n\nAssistant: '
    text = text[len(messages[-1]['content']) + 19:]
    text = text.strip()
    return text
