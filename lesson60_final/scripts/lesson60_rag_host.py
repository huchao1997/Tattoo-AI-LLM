"""Local WSL RAG service reuses lesson 40 retrieval and the already running V3 API."""
import sys,os,hmac,threading
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI,Header,HTTPException
from pydantic import BaseModel,ConfigDict,StrictStr,Field
import lesson60_rag_client as contract
PROJECT=Path(__file__).resolve().parents[1]
OLD=PROJECT.parent/'scripts'
# Keep old RAG modules at their original paths so model/document paths stay correct.
sys.path.insert(0,str(OLD))
os.environ['HF_HUB_OFFLINE']='1'
lock=threading.Lock()
class Question(BaseModel):
    model_config=ConfigDict(extra='forbid')
    question:StrictStr=Field(min_length=1,max_length=500)

def create_app(engine=None, token=None):
    @asynccontextmanager
    async def lifespan(app):
        secret=token or next((x.partition('=')[2] for x in (PROJECT/'.env').read_text().splitlines() if x.startswith('RAG_TOKEN=')), '')
        if len(secret)<32: raise RuntimeError('RAG_TOKEN missing')
        app.state.secret=secret
        if engine is None:
            import rag_knowledge_pro_v2 as old
            import rag_prompt_experiment as prompt
            prompt.API='http://127.0.0.1:7895/chat'
            p=old.Pro(device='cpu'); print(p.rebuild(),flush=True)
            if p.dirty or p.engine is None: raise RuntimeError('RAG build failed')
            app.state.engine=p
        else: app.state.engine=engine
        yield
    app=FastAPI(title='Lesson60 private teaching RAG',lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    def authorize(auth):
        if not hmac.compare_digest((auth or '').encode(),('Bearer '+app.state.secret).encode()): raise HTTPException(401,'unauthorized')
    @app.get('/health')
    def health(authorization:str|None=Header(None)):
        authorize(authorization);return {'status':'ok','service':'lesson60-rag'}
    @app.post('/query')
    def ask(body:Question,authorization:str|None=Header(None)):
        authorize(authorization); q=body.question.strip()
        if not q or '\ufffd' in q: raise HTTPException(422,'invalid question')
        if contract.business_request(q): return contract.blocked()
        try:
            with lock: x=app.state.engine.query(q)
            rows=[{k:str(r[k]) for k in ('source','location','content')} for r in x['context']]
            answer=x['answer']; refused=not x['allow'] or any(w in answer for w in ('资料不足','无法确认','不能确认','无法回答','未找到'))
            return contract.validate(dict(status='refused' if refused else 'answered',answer=answer,sources=rows,called_model=bool(x['called']),teaching=True))
        except Exception: raise HTTPException(503,'RAG unavailable') from None
    return app
app=create_app()
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=7901,workers=1)
