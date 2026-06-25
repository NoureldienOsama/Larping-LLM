# Larping-LLM
LARPING DETECTOR


%%writefile app.py

import os
import json
import torch
import requests

from fastapi import FastAPI
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype="auto"
)

print("Model loaded")

# ❌ FIX: getenv was wrong (must be variable name, not key itself)
TAVILY_API_KEY = os.getenv("-----")

def search_web(query):
    url = "https://api.tavily.com/search"

    payload = {
        "api_key": TAVILY_API_KEY,
        "query": query,
        "max_results": 5,
        "search_depth": "basic"
    }

    r = requests.post(url, json=payload, timeout=10)

    if r.status_code != 200:
        return []

    return r.json().get("results", [])

def build_context(results):
    text = []

    for r in results:
        text.append(f"{r.get('content','')} SOURCE: {r.get('url','')}")

    return "\n".join(text[:5])

def run_llm(messages):

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False
        )

    return tokenizer.decode(
        output[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )

SYSTEM_PROMPT = """
Return JSON only:
{
  "verdict": "TRUE|FALSE|MISLEADING|UNCERTAIN",
  "confidence": 0-1,
  "correction": "...",
  "reasoning": "..."
}
"""

def fact_check(claim):

    results = search_web(claim)
    context = build_context(results)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CLAIM:\n{claim}\n\nEVIDENCE:\n{context}"}
    ]

    raw = run_llm(messages)

    try:
        return json.loads(raw)
    except:
        return {
            "verdict": "UNCERTAIN",
            "confidence": 0.0,
            "correction": raw,
            "reasoning": "parse error"
        }

def tone_layer(result):

    if result["verdict"] == "FALSE" and result["confidence"] >= 0.90:
        result["message"] = "Stop larping."
    elif result["verdict"] == "FALSE":
        result["message"] = "Incorrect claim."
    elif result["verdict"] == "TRUE":
        result["message"] = "Correct."
    else:
        result["message"] = "Uncertain."

    return result


app = FastAPI()

class Query(BaseModel):
    text: str


@app.get("/")
def home():
    return {"status": "ok"}


@app.post("/test-llm")
def test_llm(query: Query):
    result = fact_check(query.text)   # uses LLM + web
    result = tone_layer(result)
           # applies your message logic

    return result


    from pyngrok import ngrok

ngrok.set_auth_token("----")
from pyngrok import ngrok

public_url = ngrok.connect(8000)
print("PUBLIC URL:", public_url)
!uvicorn app:app --host 0.0.0.0 --port 8000 &
