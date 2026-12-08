"""Mock RAG + real FastAPI/JWT; no live external DB/model or retrieval claim."""
import secrets
from fastapi.testclient import TestClient
import lesson58_gateway as g
import lesson58_selftest as prev
import lesson60_rag_client as rag
import lesson60_rag_host as host

class Engine:
    def __init__(self): self.calls=[]; self.fail=False
    def query(self,q):
        self.calls.append(q)
        if self.fail: raise RuntimeError('offline')
        if q=='未知资料': return dict(allow=False,answer='资料不足，无法确认。',context=[],called=False)
        return dict(allow=True,answer='RL主要用于勾线。',context=[dict(source='demo.txt',location='第1段',content='RL主要用于勾线。')],called=True)

def main():
    n=0
    def ck(name,ok):
        nonlocal n
        assert ok,name; n+=1;print('PASS',name,flush=True)
    token=secrets.token_hex(32); engine=Engine(); headers={'Authorization':'Bearer '+token}
    with TestClient(host.create_app(engine=engine,token=token)) as h:
        def call(q):
            x=h.post('/query',json={'question':q},headers=headers)
            if x.status_code!=200: raise RuntimeError('RAG HTTP failure')
            return rag.validate(x.json())
        ck('host token required',h.get('/health').status_code==401)
        ck('host health',h.get('/health',headers=headers).status_code==200)
        ck('host grounded output',call('RL主要用于什么？')['sources'][0]['source']=='demo.txt')
        ck('host refuses unknown',call('未知资料')['status']=='refused')
        b=len(engine.calls); ck('host blocks stock',call('查询库存')['status']=='refused' and len(engine.calls)==b)
        ck('host invalid format',h.post('/query',json={'question':'','extra':1},headers=headers).status_code==422)
        try: rag.validate({'status':'answered','answer':'x','sources':[],'called_model':True,'teaching':True}); ok=False
        except ValueError: ok=True
        ck('missing evidence rejected',ok)
        repo=prev.Repo();store=prev.Store();pw=secrets.token_hex(16);repo.create('admin',pw,'admin');repo.create('staff',pw,'staff');repo.create('sales',pw,'sales')
        async def health(): return True
        with TestClient(g.create_app(repo=repo,store=store,key=secrets.token_hex(32),health=health,db_health=lambda:True,knowledge_query=call,rate_cap=5)) as c:
            def login(name): return {'Authorization':'Bearer '+c.post('/login',json={'username':name,'password':pw}).json()['access_token']}
            a,f,s=[login(name) for name in ('admin','staff','sales')]
            def ask(q,headers=None): return c.post('/knowledge',json={'question':q},headers=headers)
            ck('portal',c.get('/').status_code==200 and '企业智能助手' in c.get('/').text)
            ck('RAG unauthenticated',ask('RL').status_code==401)
            b=len(engine.calls); ck('staff RAG denied before retrieval',ask('RL',f).status_code==403 and len(engine.calls)==b)
            ck('admin RAG',ask('RL',a).json()['status']=='answered')
            ck('sales RAG',ask('RL',s).json()['sources'][0]['source']=='demo.txt')
            ck('RAG audit',any(x['event']=='knowledge' and x['status']=='answered' for x in c.get('/audit',headers=a).json()['records']))
            engine.fail=True; ck('RAG failure closed',ask('RL',a).status_code==503); engine.fail=False
            ck('RAG rejects extra fields',c.post('/knowledge',json={'question':'RL','session_id':'x'},headers=a).status_code==422)
            ck('RAG shared rate limit',any(ask('库存',s).status_code==429 for _ in range(6)))
    print(f'{n}/{n} PASS mock RAG/portal tests')
if __name__=='__main__': main()
