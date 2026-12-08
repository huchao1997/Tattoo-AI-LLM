"""Local teaching gateway. One worker; Redis persists only verified memory."""
import asyncio, json, os, secrets, re
from dataclasses import asdict
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictStr
import lesson56_gateway as old_gateway
import lesson50_mcp_agent as mcp
import lesson48_memory_agent as mem
import lesson57_mysql as mysql
import lesson50_mcp_server as server
TTL=1800
PREFIX='tattoo57:session:'
MODEL=old_gateway.MODEL_ID
class Request(BaseModel):
    model_config=ConfigDict(extra='forbid')
    session_id: StrictStr | None = None
    questions: list[StrictStr]=Field(min_length=1,max_length=8)

def decode_memory(raw):
    d=json.loads(raw)
    if not isinstance(d,dict) or set(d)!=set(asdict(mem.Memory())): raise ValueError('invalid memory')
    if d['last_tool'] is None:
        if d!=asdict(mem.Memory()): raise ValueError('invalid empty memory')
    else:
        t=d['last_tool']
        if t=='get_order':
            if d['sku'] is not None or d['quantity'] is not None: raise ValueError('mixed memory')
            a={'order_id':d['order_id']}
        else:
            if d['order_id'] is not None: raise ValueError('mixed memory')
            a={'sku':d['sku']}
            if t=='get_quote': a['quantity']=d['quantity']
            elif d['quantity'] is not None: raise ValueError('invalid quantity memory')
        if server.validate(t,a)['arguments']!=a: raise ValueError('noncanonical memory')
    return mem.Memory(**d)

@asynccontextmanager
async def live_session():
    # Path argument is retained for the previous client signature; MySQL server never opens it.
    async with mcp.connect_mcp('/tmp/not-used.db') as client:
        yield mcp.Session(lambda plan:mcp.remote_call(client,plan))

def live_redis():
    import redis.asyncio as redis
    return redis.Redis(host=os.getenv('REDIS_HOST','redis'),password=os.environ['REDIS_PASSWORD'],decode_responses=True,socket_timeout=5,socket_connect_timeout=5)

def create_app(*,store=None,health=old_gateway.live_health,db_health=mysql.health,session_factory=live_session):
    @asynccontextmanager
    async def lifespan(app):
        app.state.store=store if store is not None else live_redis()
        yield
        if store is None: await app.state.store.aclose()
    app=FastAPI(title='Tattoo AI | Lesson 57',version='1.0',description='本机只读教学；session_id为秘密随机令牌，不代表已实现用户登录。',lifespan=lifespan)
    lock=asyncio.Lock()
    @app.get('/health')
    async def status():
        try:
            await asyncio.to_thread(db_health)
            await app.state.store.ping()
            await health()
            return {'status':'ok','database':'MySQL readonly teaching','memory':'Redis','ttl_seconds':TTL,'model':MODEL,'dtype':'bf16'}
        except Exception: raise HTTPException(503,'MySQL、Redis或模型服务不可用') from None
    @app.post('/agent')
    async def agent(request:Request):
        if any(not q.strip() or len(q)>500 or '\ufffd' in q for q in request.questions): raise HTTPException(422,'问题必须为1至500字符')
        sid=request.session_id
        if sid is not None and not re.fullmatch('[0-9a-f]{64}',sid): raise HTTPException(422,'会话令牌格式错误')
        # Only one worker allowed. Cross-process locking and auth are next lesson.
        async with lock:
            r=app.state.store
            key=None
            try:
                if sid is None:
                    sid=secrets.token_hex(32); key=PREFIX+sid
                    if not await r.set(key,json.dumps(asdict(mem.Memory())),ex=TTL,nx=True): raise RuntimeError('session collision')
                    memory=mem.Memory()
                else:
                    key=PREFIX+sid; raw=await r.get(key)
                    if raw is None: raise HTTPException(404,'会话不存在或已过期，请开启新会话')
                    memory=decode_memory(raw)
                await health()
                async with session_factory() as session:
                    session.memory=memory; rows=[]
                    for q in request.questions:
                        x=await session.run(q)
                        if x['status'] in ('mcp_error','api_error','workflow_error') or any(a['status'] in ('mcp_error','api_error') for a in x.get('steps',[])):
                            raise RuntimeError('dependency error')
                        rows.append({'question':q,'status':x['status'],'answer':x['answer'],'node_trace':x['node_trace'],'tools':[t for step in x['steps'] for t in step['trace']]})
                    # Only validated state; never persist price, stock, or conversation transcript.
                    value=json.dumps(asdict(session.memory),ensure_ascii=False); decode_memory(value)
                    if not await r.set(key,value,ex=TTL,xx=True): raise RuntimeError('session expired')
                return {'teaching':True,'model':MODEL,'memory_scope':'redis_session','session_id':sid,'ttl_seconds':TTL,'results':rows}
            except HTTPException: raise
            except Exception:
                if key:
                    try: await r.delete(key)
                    except Exception: pass
                raise HTTPException(503,'业务依赖或会话异常；请新建会话') from None
    return app
app=create_app()
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='0.0.0.0',port=8000,workers=1)
