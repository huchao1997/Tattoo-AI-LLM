"""Bounded local RAG HTTP contract; no proxy, redirect, or business DB fallback."""
import json, os, re, unicodedata
from urllib.request import Request,build_opener,ProxyHandler,HTTPRedirectHandler
from lesson42_function_calling_v2_1 import no_duplicate_keys
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def business_request(q):
    q=unicodedata.normalize('NFKC',q).lower()
    # Conservative teaching mode; not a general security classifier.
    return bool(re.search(r'库存|现货|价格|单价|报价|多少钱|金额|订单|扣减|删除|修改|交期|发货日期|交货日期|生产周期|stock|inventory|price|quote|order|shipment|lead\s*time',q))

def blocked():
    return {'status':'refused','answer':'涉及实时业务或修改请求，请使用有权限的业务查询接口；知识库不提供实时业务数据。','sources':[],'called_model':False,'teaching':True}

def validate(obj):
    if not isinstance(obj,dict) or set(obj)!={'status','answer','sources','called_model','teaching'}: raise ValueError('bad RAG response')
    if obj['status'] not in ('answered','refused') or obj['teaching'] is not True or type(obj['called_model']) is not bool: raise ValueError('bad RAG status')
    if not isinstance(obj['answer'],str) or not 1<=len(obj['answer'])<=6000: raise ValueError('bad RAG answer')
    rows=obj['sources']
    if not isinstance(rows,list) or len(rows)>100 or (obj['status']=='answered' and not rows): raise ValueError('bad RAG sources')
    for r in rows:
        if not isinstance(r,dict) or set(r)!={'source','location','content'} or not all(isinstance(v,str) and 0<len(v)<=6000 for v in r.values()): raise ValueError('bad RAG source')
    if sum(len(r['content']) for r in rows)>5000: raise ValueError('RAG context too large')
    return obj

def query(q):
    if business_request(q): return blocked()
    token=os.environ['RAG_TOKEN']
    if len(token)<32: raise ValueError('bad RAG credentials')
    req=Request(os.environ.get('RAG_URL','http://host.docker.internal:7901')+'/query',data=json.dumps({'question':q},ensure_ascii=False).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+token})
    with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=150) as r:
        raw=r.read(262145)
        if r.status!=200 or r.headers.get_content_type()!='application/json' or len(raw)>262144: raise ValueError('bad RAG HTTP response')
    return validate(json.loads(raw.decode('utf-8'),object_pairs_hook=no_duplicate_keys))
