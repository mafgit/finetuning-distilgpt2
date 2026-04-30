
import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import streamlit as st
from typing import List, Dict
import threading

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

model = None
tokenizer = None

context_limit = 1024
max_new_tokens = 384
max_input_tokens = 640

def run_model(version, messages: List[Dict]):
    global model, tokenizer

    if model is None or tokenizer is None:
        model, tokenizer = load_model(version)

    formatted = format_conversation(messages)

    inputs = tokenizer(formatted, return_tensors='pt', truncation=True, max_length=max_input_tokens)
    prompt_token_count = inputs.input_ids.shape[1]

    full_text = ''

    def stream_generator():
        nonlocal full_text
        global tokenizer, model

        streamer = TextIteratorStreamer(tokenizer=tokenizer, skip_prompt=True, skip_special_tokens=True)
            
        kwargs = dict(
            **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, streamer=streamer
        )

        thread = threading.Thread(target=model.generate, kwargs=kwargs)
        thread.start()



        if streamer is not None:
            for text in streamer:
                full_text += text
                yield text

        
    
    st.write_stream(stream_generator)

    output_token_count = len(tokenizer.encode(full_text))
    st.session_state['context_window'] = (output_token_count + prompt_token_count) / context_limit

    was_truncated = False
    if output_token_count == max_new_tokens:
        was_truncated = True

    return full_text, was_truncated
