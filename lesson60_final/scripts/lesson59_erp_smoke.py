"""Run inside ERP container; real HTTP service and MySQL reader checks."""
import json,os
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError
from contextlib import closing
import lesson57_mysql as mysql
import pymysql
BASE='http://127.0.0.1:8000'; KEY=os.environ['ERP_TOKEN']
def ask(path='/v1/query',body=None,token=KEY):
    h={'Content-Type':'application/json'}
    if token is not None:h['Authorization']='Bearer '+token
    r=Request(BASE+path,data=None if body is None else json.dumps(body).encode(),headers=h)
    try:
        with build_opener(ProxyHandler({})).open(r,timeout=10) as x:return x.status,json.load(x)
    except HTTPError as e:return e.code,{}
def main():
    results=[]
    def ck(n,v):results.append(bool(v));print('PASS' if v else 'FAIL',n,flush=True)
    def plan(t,**a):return dict(tool=t,arguments=a)
    ck('ERP health',ask('/health')[0]==200)
    ck('missing token',ask('/health',token=None)[0]==401)
    ck('wrong token',ask('/health',token='invalid')[0]==401)
    for t,a,v in [('get_stock',{'sku':'TEST-1203RL'},1200),('get_price',{'sku':'TEST-1007RS'},'18.50'),('get_quote',{'sku':'TEST-1209M1','quantity':401},'8020.00'),('get_order',{'order_id':'DEMO-0002'},'925.00')]:
        code,obj=ask(body=plan(t,**a));r=obj.get('result');ck(t,code==200 and obj.get('source','').startswith('ERP.HTTP.') and (r.get('total_yuan') if isinstance(r,dict) else r)==v)
    for n,q,code in [('negative',plan('get_quote',sku='TEST-1203RL',quantity=-3),422),('fractional',plan('get_quote',sku='TEST-1203RL',quantity=2.5),422),('bool',plan('get_quote',sku='TEST-1203RL',quantity=True),422),('write',plan('delete_order',order_id='DEMO-0001'),422),('extra argument',plan('get_stock',sku='TEST-1203RL',price=1),422),('missing record',plan('get_stock',sku='TEST-9999RL'),404)]:ck(n,ask(body=q)[0]==code)
    with closing(mysql.connect()) as c,c.cursor() as cur:
        try:cur.execute('UPDATE inventory SET stock=stock WHERE 1=0')
        except pymysql.MySQLError as e:ck('MySQL reader write denied',e.args[0] in (1142,1143))
        else:ck('MySQL reader write denied',False)
    ck('stock unchanged',mysql.execute('get_stock',{'sku':'TEST-1203RL'})==1200)
    print(json.dumps({'mode':'lesson59_real_erp_http_mysql','passed':sum(results),'total':len(results)}))
    if not all(results):raise SystemExit(1)
if __name__=='__main__':main()
