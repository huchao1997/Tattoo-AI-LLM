"""Local contract tests: real FastAPI validation, fake DB; no real Docker/MCP."""
import json,tempfile,os
from pathlib import Path
from contextlib import closing
from types import SimpleNamespace
from fastapi.testclient import TestClient
import lesson44_sqlite_database as db
import lesson57_mysql as mysql
import lesson59_erp_api as api
import lesson59_erp_client as erp
import lesson50_mcp_server as server
import lesson50_mcp_agent as mcp

def main():
    n=0
    def ck(name,ok):
        nonlocal n
        assert ok,name;n+=1;print('PASS',name,flush=True)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'demo.db';db.init_database(path);before=path.read_bytes()
        def fetch(sql,args):
            with closing(db.connect(path)) as c:r=c.execute(sql.replace('%s','?'),args).fetchone()
            if not r:raise ValueError('missing')
            return dict(r)
        token='a'*64;headers={'Authorization':'Bearer '+token};bad={'Authorization':'Bearer wrong'}
        with TestClient(api.create_app(lambda t,a:mysql.execute(t,a,fetch),lambda:True,token)) as c:
            def query(t,**a):return dict(tool=t,arguments=a)
            def post(p):return c.post('/v1/query',json=p,headers=headers)
            ck('health',c.get('/health',headers=headers).status_code==200)
            ck('missing token',c.get('/health').status_code==401)
            ck('wrong token',c.get('/health',headers=bad).status_code==401)
            for t,a,v in [('get_stock',{'sku':'TEST-1203RL'},1200),('get_price',{'sku':'TEST-1007RS'},'18.50'),('get_quote',{'sku':'TEST-1209M1','quantity':401},'8020.00'),('get_order',{'order_id':'DEMO-0002'},'925.00')]:
                p=query(t,**a);r=post(p);obj=r.json();val=obj.get('result');ck(t,r.status_code==200 and obj['source']==erp.SOURCES[t] and (val['total_yuan'] if isinstance(val,dict) else val)==v)
                def mocked(plan):return post(plan).json()
                original=erp.query;erp.query=mocked
                try:ck('MCP adapter '+t,server.execute(t,a,path)==obj)
                finally:erp.query=original
            for q in [query('get_quote',sku='TEST-1203RL',quantity=-3),query('get_quote',sku='TEST-1203RL',quantity=2.5),query('get_quote',sku='TEST-1203RL',quantity=True),query('get_stock',sku='TEST-1203RL',price=1),query('delete_order',order_id='DEMO-0001'),query('get_stock',sku="x' OR 1=1"),query('get_stock',sku='1203RL')]:ck('invalid '+str(q),post(q).status_code==422)
            ck('missing record',post(query('get_stock',sku='TEST-9999RL')).status_code==404)
            p=query('get_quote',sku='TEST-1203RL',quantity=500);obj=post(p).json();obj['result']['total_yuan']='1.00'
            original=erp.query;erp.query=lambda p:obj
            try:
                try:server.execute(p['tool'],p['arguments'],path)
                except erp.ERPUnavailable:ck('invalid ERP amount rejected',True)
                else:ck('invalid ERP amount rejected',False)
            finally:erp.query=original
            try:mcp.decode_result(SimpleNamespace(isError=False,content=[SimpleNamespace(type='text',text='{"error":"erp_unavailable"}')]),p)
            except RuntimeError:ck('ERP outage propagated',True)
            else:ck('ERP outage propagated',False)
        def fail(*a):raise ConnectionError()
        with TestClient(api.create_app(fail,fail,token)) as c:
            ck('DB health outage',c.get('/health',headers=headers).status_code==503)
            ck('DB query outage',c.post('/v1/query',json=query('get_stock',sku='TEST-1203RL'),headers=headers).status_code==503)
        ck('business DB unchanged',path.read_bytes()==before)
    print(f'{n}/{n} local ERP contract tests')
if __name__=='__main__':main()
