"""Live end-to-end checks; secret through stdin, never logged."""
import sys,json,secrets
from lesson59_smoke import http

def main():
    pwd=sys.stdin.readline().strip()
    if not pwd: raise SystemExit('Provide local admin password via stdin.')
    rows=[]
    def ck(n,ok):
        rows.append({'name':n,'passed':bool(ok)}); print('PASS' if ok else 'FAIL',n,flush=True)
    code,a=http('/login',{'username':'admin','password':pwd});ck('admin login',code==200 and a.get('role')=='admin')
    if code!=200: raise SystemExit('Admin login failed')
    t=a['access_token']; q=lambda question,token=t:http('/knowledge',{'question':question},token)
    ck('unauthenticated knowledge rejected',q('RL',None)[0]==401)
    name='staff_'+secrets.token_hex(5); pw=secrets.token_hex(16)
    c,_=http('/users',{'username':name,'password':pw,'role':'staff'},t);ck('create staff',c==201)
    c,b=http('/login',{'username':name,'password':pw});ck('staff login',c==200)
    if c!=200: raise SystemExit('Staff login failed')
    ck('staff knowledge denied',q('RL主要用于什么？',b['access_token'])[0]==403)
    c,x=q('查询1203RL库存');ck('RAG live business denied',c==200 and x.get('status')=='refused' and x.get('sources')==[] and x.get('called_model') is False)
    c,x=q('哪种纹身针适合勾线？');ok=c==200 and x.get('status')=='answered' and bool(x.get('sources')) and any(w in x.get('answer','') for w in ('RL','Round Liner'))
    ck('RAG RL answer and evidence (proxy)',ok)
    if c==200: print(json.dumps({'rag_example':x},ensure_ascii=False),flush=True)
    c,x=q('TEST-9999RL的针径是多少？');ck('unknown RAG refuses',c==200 and x.get('status')=='refused')
    c,x=q('TEST-1203RL的针径是多少？');ck('RAG exact SKU field',c==200 and x.get('status')=='answered' and x.get('called_model') is False and '0.35mm' in x.get('answer','').replace(' ',''))
    c,x=http('/agent',{'questions':['查询1203RL库存']},t);tool=x.get('results',[{}])[0].get('tools',[]) if c==200 else []
    ck('ERP route still live',bool(tool) and tool[0].get('result')==1200 and tool[0].get('source','').startswith('ERP.HTTP.'))
    c,x=http('/audit',token=t);ck('RAG audited',c==200 and any(a.get('event')=='knowledge' for a in x.get('records',[])))
    print(json.dumps({'mode':'lesson60_live_portal_rag_erp','passed':sum(x['passed'] for x in rows),'total':len(rows),'records':rows},ensure_ascii=False,indent=2))
    if not all(x['passed'] for x in rows): raise SystemExit(1)
if __name__=='__main__': main()
