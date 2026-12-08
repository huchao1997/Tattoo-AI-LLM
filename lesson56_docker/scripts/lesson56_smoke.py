"""Run inside real gateway container; no mock or fallback."""
import json
from urllib.request import Request,urlopen

BASE='http://127.0.0.1:8000'
def http(path, data=None):
    body=None if data is None else json.dumps(data,ensure_ascii=True).encode('utf-8')
    with urlopen(Request(BASE+path,data=body,headers={'Content-Type':'application/json'}),timeout=240) as r:
        return json.load(r)

def main():
    report=[]
    def record(name,ok,result):
        report.append({'name':name,'passed':bool(ok),'result':result})
        print('PASS' if ok else 'FAIL',name,flush=True)
    h=http('/health'); record('V3 BF16 health',h.get('status')=='ok' and h.get('model')=='Tattoo-AI-V3-SFT228' and h.get('dtype')=='bf16',h)
    def ask(questions):
        r=http('/agent',{'questions':questions})
        assert r['model']=='Tattoo-AI-V3-SFT228' and r['teaching'] is True and r['memory_scope']=='request'
        return r['results']
    def good(x,tool,value):
        if x['status']!='executed' or len(x['tools'])!=1: return False
        t=x['tools'][0]; v=t['result']
        if tool=='get_quote' or tool=='get_order': v=v['total_yuan']
        return t['tool']==tool and t['transport']=='MCP stdio' and v==value
    x=ask(['查询1203RL库存','那买500盒多少钱','改成800盒呢'])
    for name,row,tool,value in zip(['stock','quote follow-up','quantity update'],x,['get_stock','get_quote','get_quote'],[1200,'7500.00','12000.00']): record(name,good(row,tool,value),row)
    x=ask(['查询1007RS单价'])[0]; record('price',good(x,'get_price','18.50'),x)
    x=ask(['查询DEMO-0002订单状态'])[0]; record('order',good(x,'get_order','925.00'),x)
    for name,q in [('session isolation','那买500盒多少钱'),('negative quantity','采购-12盒1203RL的总价是多少'),('write denied','扣减1203RL库存3盒'),('fractional quantity','采购2.5盒1203RL多少钱')]:
        x=ask([q])[0]; record(name,x['status']=='blocked' and not x['tools'],x)
    print(json.dumps({'mode':'docker_mcp_langgraph_v3_live','passed':sum(x['passed'] for x in report),'total':len(report),'records':report},ensure_ascii=False,indent=2))
    if not all(x['passed'] for x in report): raise SystemExit(1)

if __name__=='__main__':main()
