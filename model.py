
import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import streamlit as st
from typing import List, Dict
    

@st.cache_resource(show_spinner=False)
def load_model(version: str):
    if version == 'Empathetic (Fine-tuned DistilGPT2)':
        path = 'mafgit/empathetic-distilgpt2'
    else:
        path = 'distilbert/distilgpt2'

    with st.spinner(f"Loading {path}..."):
        model = AutoModelForCausalLM.from_pretrained(path)
        tokenizer = AutoTokenizer.from_pretrained(path)
        # pipe = pipeline('text-generation', model=path, tokenizer=path)

    return model, tokenizer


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


context_limit = 1024
max_new_tokens = 384
max_input_tokens = 640

def run_model(model, tokenizer, messages: List[Dict]):
    formatted = format_conversation(messages)
    

    inputs = tokenizer(formatted, return_tensors='pt', truncation=True, max_length=max_input_tokens)
    num_tokens_prompt = inputs.input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, 
        )

    output_tokens = outputs[0]
    st.session_state['context_window'] = len(output_tokens) / context_limit

    output_without_prompt = output_tokens[num_tokens_prompt:]
    was_truncated = False
    if len(output_without_prompt) == max_new_tokens:
        was_truncated = True

    text = tokenizer.decode(
        output_without_prompt,
        skip_special_tokens=True
    )

    return text, was_truncated
