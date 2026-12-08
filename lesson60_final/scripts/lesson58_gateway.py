"""Lesson 58: authenticated local teaching API, one worker, no write business tools."""
import asyncio, json, os, secrets, re, time, logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from fastapi import FastAPI, HTTPException, Depends, Request as HTTPRequest
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, ConfigDict, Field, StrictStr, SecretStr
import lesson57_gateway as prev
import lesson58_auth as auth
import lesson48_memory_agent as mem
import lesson50_mcp_agent as mcp
import lesson59_erp_client as erp
import lesson60_rag_client as rag
from fastapi.responses import HTMLResponse
from pathlib import Path

PREFIX='tattoo60:session:'; TTL=1800; MODEL=prev.MODEL
RATE_LUA="local n=redis.call('INCR',KEYS[1]); if n==1 then redis.call('EXPIRE',KEYS[1],ARGV[1]) end; return n"
class UTF8Response(JSONResponse): media_type='application/json; charset=utf-8'
class Login(BaseModel):
    model_config=ConfigDict(extra='forbid')
    username: StrictStr=Field(min_length=1,max_length=40,pattern=r'^[a-z][a-z0-9_]{0,39}$')
    password: SecretStr=Field(min_length=1,max_length=128)
class NewUser(Login):
    role: StrictStr
class Knowledge(BaseModel):
    model_config=ConfigDict(extra="forbid")
    question: StrictStr=Field(min_length=1,max_length=500)
class Agent(prev.Request):
    questions:list[StrictStr]=Field(min_length=1,max_length=4)

async def limit(store,key,cap):
    try: n=await store.eval(RATE_LUA,1,'tattoo60:rate:'+key,60)
    except Exception: raise HTTPException(503,'限流服务不可用') from None
    if n>cap: raise HTTPException(429,'请求过多，请稍后重试',headers={'Retry-After':'60'})

def create_app(*,repo=None,store=None,key=None,health=prev.old_gateway.live_health,db_health=erp.health,session_factory=prev.live_session,rate_cap=20,queue_cap=4,queue_timeout=15,knowledge_query=rag.query):
    repo=repo or auth.Repo(); lock=asyncio.Lock(); pending=0; bearer=HTTPBearer(auto_error=False)
    @asynccontextmanager
    async def lifespan(app):
        app.state.key=key or os.environ['JWT_SECRET']
        if len(app.state.key)<32: raise RuntimeError('JWT secret too short')
        app.state.store=store if store is not None else prev.live_redis()
        yield
        if store is None: await app.state.store.aclose()
    app=FastAPI(title='Tattoo AI | Lesson 60',description='本机教学；管理员创建账号；无真实客户数据；仅只读业务工具。',default_response_class=UTF8Response,lifespan=lifespan)
    events={'/login':'login','/users':'create_user','/me':'me','/agent':'agent','/audit':'audit_read','/knowledge':'knowledge'}
    async def db(fn,*args):
        try: return await asyncio.to_thread(fn,*args)
        except ValueError: raise
        except Exception: raise HTTPException(503,'账号或审计数据库不可用') from None
    @app.exception_handler(RequestValidationError)
    async def validation(request,exc): return UTF8Response({'detail':'请求格式无效'},status_code=422)
    @app.middleware('http')
    async def audit(request,call_next):
        rid=secrets.token_hex(16); request.state.actor=None; request.state.outcome=None
        event=events.get(request.url.path)
        if event:
            try: await db(repo.audit,rid,None,event,'started')
            except Exception: return UTF8Response({'detail':'审计不可用'},status_code=503)
        try: response=await call_next(request)
        except Exception: response=UTF8Response({'detail':'服务异常'},status_code=503)
        if event:
            outcome=request.state.outcome or str(response.status_code)
            try: await db(repo.audit,rid,request.state.actor,event,outcome)
            except Exception: return UTF8Response({'detail':'审计不可用'},status_code=503)
            logging.getLogger('uvicorn.error').info('audit request=%s event=%s status=%s',rid,event,outcome)
        response.headers['X-Request-ID']=rid
        return response
    async def identity(request:HTTPRequest,credentials:HTTPAuthorizationCredentials|None=Depends(bearer)):
        try:
            if credentials is None: raise ValueError()
            uid=auth.decode(credentials.credentials,app.state.key)
        except Exception: raise HTTPException(401,'身份认证失败',headers={'WWW-Authenticate':'Bearer'}) from None
        u=await db(repo.by_uid,uid)
        if not u or u['role'] not in auth.ROLES: raise HTTPException(401,'账号不可用')
        request.state.actor=uid; return u
    def require_admin(u):
        if u['role']!='admin': raise HTTPException(403,'需要管理员权限')
    @app.get('/health')
    async def status():
        try:
            await asyncio.to_thread(db_health); await db(repo.health); await app.state.store.ping(); await health()
            return {'status':'ok','database':'ERP HTTP → MySQL readonly teaching','erp':'mock ERP v1','memory':'Redis','model':MODEL,'dtype':'bf16','auth':'JWT','workers':1}
        except Exception: raise HTTPException(503,'依赖服务不可用') from None
    @app.post('/login')
    async def login(body:Login,request:HTTPRequest):
        # Global login limit for localhost teaching, not a public anti-abuse system.
        await limit(app.state.store,'login',20)
        u=await db(repo.by_name,body.username)
        encoded=u['password_hash'] if u else '0'*32+'$'+'0'*64
        valid=await asyncio.to_thread(auth.verify,body.password.get_secret_value(),encoded)
        if not u or not valid: raise HTTPException(401,'用户名或密码错误')
        request.state.actor=u['uid']
        return {'access_token':auth.issue(u['uid'],app.state.key),'token_type':'bearer','expires_in':1800,'role':u['role']}
    @app.get('/me')
    async def me(u=Depends(identity)): return {k:u[k] for k in ('uid','username','role')}
    @app.post('/users',status_code=201)
    async def users(body:NewUser,u=Depends(identity)):
        require_admin(u)
        pwd=body.password.get_secret_value()
        if len(pwd)<12 or body.role not in {'sales','staff'}: raise HTTPException(422,'密码至少12字符；仅创建销售或员工')
        try: return await db(repo.create,body.username,pwd,body.role)
        except ValueError: raise HTTPException(409,'用户名已存在') from None
    @app.get('/audit')
    async def audits(u=Depends(identity)):
        require_admin(u); return {'records':await db(repo.recent)}
    @app.post('/agent')
    async def agent(body:Agent,request:HTTPRequest,u=Depends(identity)):
        nonlocal pending
        if any(not q.strip() or len(q)>500 or '\ufffd' in q for q in body.questions): raise HTTPException(422,'问题必须为1至500字符')
        sid=body.session_id
        if sid is not None and not re.fullmatch('[0-9a-f]{64}',sid): raise HTTPException(422,'会话令牌格式错误')
        await limit(app.state.store,'agent:'+u['uid'],rate_cap)
        if pending>=queue_cap: raise HTTPException(429,'GPU队列已满',headers={'Retry-After':'5'})
        pending+=1; acquired=False; r=app.state.store; session_key=None
        try:
            try: await asyncio.wait_for(lock.acquire(),timeout=queue_timeout); acquired=True
            except asyncio.TimeoutError: raise HTTPException(429,'GPU队列等待超时',headers={'Retry-After':'5'}) from None
            prefix=PREFIX+u['uid']+':'
            if sid is None:
                sid=secrets.token_hex(32); session_key=prefix+sid; memory=mem.Memory()
                if not await r.set(session_key,json.dumps(asdict(memory)),ex=TTL,nx=True): raise RuntimeError('session collision')
            else:
                session_key=prefix+sid; raw=await r.get(session_key)
                if raw is None: raise HTTPException(404,'会话不存在或已过期')
                memory=prev.decode_memory(raw)
            await health(); allowed=auth.PERMISSIONS[u['role']]
            async with session_factory() as session:
                original=session.workflow.call
                async def guarded(plan):
                    if plan['tool'] not in allowed: raise mcp.ToolError('角色无权调用此工具')
                    return await original(plan)
                session.workflow.call=guarded; session.memory=memory; rows=[]
                for q in body.questions:
                    prepared=session.workflow.prepare({'question':q,'memory_before':asdict(session.memory)})
                    if any(p['tool'] not in allowed for p in prepared.get('planned_tools',[])):
                        session.memory=mem.Memory(); rows.append({'question':q,'status':'forbidden','answer':'当前角色无权执行此业务','node_trace':['prepare','permission_denied'],'tools':[]}); continue
                    x=await session.run(q)
                    if x['status'] in ('mcp_error','api_error','workflow_error') or any(a['status'] in ('mcp_error','api_error') for a in x.get('steps',[])): raise RuntimeError('dependency error')
                    rows.append({'question':q,'status':x['status'],'answer':x['answer'],'node_trace':x['node_trace'],'tools':[t for step in x['steps'] for t in step['trace']]})
                value=json.dumps(asdict(session.memory),ensure_ascii=False); prev.decode_memory(value)
                if not await r.set(session_key,value,ex=TTL,xx=True): raise RuntimeError('session expired')
            request.state.outcome='forbidden' if any(x['status']=='forbidden' for x in rows) else 'blocked' if any(x['status'] not in ('executed','reset') for x in rows) else 'executed'
            return {'teaching':True,'model':MODEL,'session_id':sid,'ttl_seconds':TTL,'results':rows}
        except HTTPException: raise
        except Exception:
            if session_key:
                try: await r.delete(session_key)
                except Exception: pass
            raise HTTPException(503,'业务依赖异常，请开启新会话') from None
        finally:
            if acquired: lock.release()
            pending-=1
    @app.get('/',response_class=HTMLResponse,include_in_schema=False)
    async def portal():
        return HTMLResponse(Path(__file__).with_name('lesson60_portal.html').read_text(encoding='utf-8'),headers={'Cache-Control':'no-store','Content-Security-Policy':"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"})
    @app.post('/knowledge')
    async def knowledge(body:Knowledge,request:HTTPRequest,u=Depends(identity)):
        nonlocal pending
        # Shared teaching documents, initially restricted to admin/sales. No business tool or memory.
        if u['role'] not in ('admin','sales'): raise HTTPException(403,'当前角色无知识库权限')
        q=body.question.strip()
        if not q or '\ufffd' in q: raise HTTPException(422,'问题格式无效')
        await limit(app.state.store,'agent:'+u['uid'],rate_cap)
        if pending>=queue_cap: raise HTTPException(429,'GPU队列已满')
        pending+=1; acquired=False
        try:
            try: await asyncio.wait_for(lock.acquire(),timeout=queue_timeout); acquired=True
            except asyncio.TimeoutError: raise HTTPException(429,'GPU队列等待超时') from None
            result=await asyncio.to_thread(knowledge_query,q)
            request.state.outcome=result['status']
            return result
        except HTTPException: raise
        except Exception: raise HTTPException(503,'知识库服务不可用') from None
        finally:
            if acquired: lock.release()
            pending-=1
    return app
app=create_app()
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='0.0.0.0',port=8000,workers=1,limit_concurrency=32)
