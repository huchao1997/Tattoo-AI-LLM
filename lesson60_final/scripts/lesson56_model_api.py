"""Host WSL GPU inference. Independent of V2 port 7892; no business execution."""
import hashlib
import json
import threading
import time
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictStr, StrictInt
from contextlib import asynccontextmanager

MODEL_ID = 'Tattoo-AI-V3-SFT228'
MODEL_PATH = Path('/mnt/d/My_LLM/08_deploy') / MODEL_ID
model = tokenizer = torch = None
lock = threading.Lock()

@asynccontextmanager
async def lifespan(app):
    global model, tokenizer, torch
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required')
    selection = json.loads(Path('/mnt/d/My_LLM/07_evaluation/V3/lesson55/selection.json').read_text(encoding='utf-8'))
    if selection.get('mode') != 'bf16' or Path(selection.get('model','')) != MODEL_PATH:
        raise RuntimeError('lesson 55 selection mismatch')
    expected = selection.get('model_sha256', {})
    files = {p.name:p for p in MODEL_PATH.iterdir() if p.is_file() and p.suffix in ('.json','.safetensors','.bin','.model','.txt','.jinja')}
    if not expected or set(files) != set(expected):
        raise RuntimeError('model file list mismatch')
    for name, path in files.items():
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024), b''): h.update(block)
        if h.hexdigest() != expected[name]:
            raise RuntimeError('model hash mismatch: '+name)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH), dtype=torch.bfloat16, device_map={'':0}, local_files_only=True)
    model.eval()
    if any(p.device.type != 'cuda' for p in model.parameters()):
        raise RuntimeError('model not entirely on CUDA')
    yield

app = FastAPI(title='Tattoo V3 BF16 host', lifespan=lifespan)

class Chat(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question: StrictStr = Field(min_length=1,max_length=12000)
    max_new_tokens: StrictInt = Field(default=160,ge=1,le=256)

@app.get('/health')
def health():
    if model is None:
        raise HTTPException(503,'model unavailable')
    return {'status':'ok','model':MODEL_ID,'dtype':'bf16','device':'cuda:0'}

@app.post('/chat')
def chat(request: Chat):
    if model is None:
        raise HTTPException(503,'model unavailable')
    from transformers import GenerationConfig
    with lock, torch.inference_mode():
        x=tokenizer.apply_chat_template([{'role':'user','content':request.question}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
        if x['input_ids'].shape[-1]>4096:
            raise HTTPException(422,'input token limit exceeded')
        x=x.to('cuda:0')
        config=GenerationConfig(max_new_tokens=request.max_new_tokens,do_sample=False,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        torch.cuda.synchronize(); start=time.perf_counter()
        y=model.generate(**x,generation_config=config)[0,x['input_ids'].shape[-1]:]
        torch.cuda.synchronize(); elapsed=time.perf_counter()-start
        return {'answer':tokenizer.decode(y,skip_special_tokens=True).strip(),'model':MODEL_ID,'generated_tokens':len(y),'seconds':elapsed}

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=7895,workers=1)
