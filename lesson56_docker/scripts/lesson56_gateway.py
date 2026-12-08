"""Lesson 56: local-only FastAPI gateway; real MCP/LangGraph, no fallback."""
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictStr
import lesson42_function_calling_v2_1 as old
import lesson44_sqlite_database as db
import lesson50_mcp_agent as mcp

MODEL_ID = 'Tattoo-AI-V3-SFT228'
DATABASE = Path(os.getenv('TATTOO_DB', '/app/10_agent/database/tattoo_demo.db'))
old.API = os.getenv('MODEL_API', 'http://host.docker.internal:7895').rstrip('/')

class Request(BaseModel):
    model_config = ConfigDict(extra='forbid')
    questions: list[StrictStr] = Field(min_length=1, max_length=8)

async def live_health():
    x = await asyncio.to_thread(old.http_json, '/health')
    if not isinstance(x, dict) or x.get('status') != 'ok' or x.get('model') != MODEL_ID or x.get('dtype') != 'bf16':
        raise RuntimeError('wrong upstream model')
    return x

@asynccontextmanager
async def live_session(database):
    async with mcp.connect_mcp(database) as client:
        yield mcp.Session(lambda plan: mcp.remote_call(client, plan))


def create_app(database=DATABASE, health=live_health, session_factory=live_session):
    app = FastAPI(title='Tattoo AI | Lesson 56', version='1.0', description='仅限本机教学模拟；只读，未实现客户身份认证。')
    lock = asyncio.Lock()

    @app.get('/health')
    async def status():
        try:
            info = await asyncio.to_thread(db.inspect_database, database)
            if info['integrity'] != 'ok' or info['foreign_key_errors'] != 0:
                raise RuntimeError('database integrity failed')
            model = await health()
            return {'status':'ok','database':'readonly teaching','model':model['model'],'dtype':model['dtype']}
        except Exception:
            raise HTTPException(503, '数据库或V3模型服务不可用') from None

    @app.post('/agent')
    async def agent(request: Request):
        if any(not q.strip() or len(q)>500 or '\ufffd' in q for q in request.questions):
            raise HTTPException(422, '每个问题必须为1至500字符的有效文本')
        # 每次HTTP请求新建独立会话，防止不同调用方记忆串线。
        async with lock:
            try:
                await health()
                async with session_factory(database) as session:
                    rows = []
                    for q in request.questions:
                        r = await session.run(q)
                        if r['status'] in ('mcp_error','api_error','workflow_error') or any(s['status'] in ('mcp_error','api_error') for s in r.get('steps',[])):
                            raise HTTPException(503, '业务依赖异常，停止剩余任务')
                        rows.append({'question':q,'status':r['status'],'answer':r['answer'],'node_trace':r['node_trace'],'tools':[t for step in r['steps'] for t in step['trace']]})
                    return {'teaching':True,'model':MODEL_ID,'memory_scope':'request','results':rows}
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(503,'MCP或模型服务不可用') from None
    return app

app = create_app()

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000, workers=1)
