"""Fixed ERP HTTP adapter. No direct DB fallback and no ambient proxy."""
import json, os
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.error import HTTPError
from lesson42_function_calling_v2_1 import no_duplicate_keys
SOURCES={'get_stock':'ERP.HTTP.inventory','get_price':'ERP.HTTP.prices','get_quote':'ERP.HTTP.inventory+prices','get_order':'ERP.HTTP.orders'}
class ERPUnavailable(RuntimeError): pass
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def request(path,body=None):
    base=os.getenv('ERP_URL','http://erp:8000').rstrip('/')
    token=os.environ.get('ERP_TOKEN','')
    if len(token)<32: raise ERPUnavailable('ERP credentials missing')
    req=Request(base+path,data=None if body is None else json.dumps(body,ensure_ascii=False).encode('utf-8'),headers={'Authorization':'Bearer '+token,'Content-Type':'application/json; charset=utf-8','Accept':'application/json'})
    try:
        with build_opener(ProxyHandler({}),NoRedirect()).open(req,timeout=8) as r:
            if r.status!=200 or r.headers.get_content_type()!='application/json': raise ERPUnavailable('bad ERP HTTP response')
            raw=r.read(65537)
            if len(raw)>65536: raise ERPUnavailable('ERP response too large')
            return json.loads(raw.decode('utf-8'),object_pairs_hook=no_duplicate_keys)
    except HTTPError as e:
        if e.code==404: raise ValueError('ERP record not found') from None
        raise ERPUnavailable('ERP HTTP error') from None
    except Exception: raise ERPUnavailable('ERP connection or payload error') from None

def health():
    try:
        if request('/health')!={'status':'ok','service':'mock-erp-v1','database':'MySQL readonly teaching'}: raise ERPUnavailable('wrong ERP health response')
    except Exception: raise ERPUnavailable('ERP unhealthy') from None
    return True

def query(plan):
    if plan['tool'] not in SOURCES: raise ValueError('unapproved tool')
    return request('/v1/query',plan)
