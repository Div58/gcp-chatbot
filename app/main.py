from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

app = FastAPI()

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained("app/model")
model = AutoModelForCausalLM.from_pretrained("app/model")

model.eval()

class ChatRequest(BaseModel):
    text: str

@app.post("/chat")
async def chat(req: ChatRequest):
    input_ids = tokenizer.encode(req.text, return_tensors="pt")
    
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=80,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_p=0.92,
            temperature=0.7
        )
    
    reply = tokenizer.decode(output[0], skip_special_tokens=True)
    return {"reply": reply}
