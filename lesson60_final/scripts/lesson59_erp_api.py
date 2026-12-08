"""Independent mock ERP service: authenticated read-only HTTP contract."""
import os,hmac
from fastapi import FastAPI,HTTPException,Header,Depends
from pydantic import BaseModel,ConfigDict,StrictStr
import lesson57_mysql as mysql
import lesson50_mcp_server as server
from lesson59_erp_client import SOURCES
class Query(BaseModel):
    model_config=ConfigDict(extra='forbid')
    tool:StrictStr
    arguments:dict

def create_app(execute=mysql.execute,check_db=mysql.health,token=None):
    app=FastAPI(title='Tattoo Mock ERP v1',docs_url=None,redoc_url=None,openapi_url=None)
    def auth(authorization:str|None=Header(default=None)):
        key=token if token is not None else os.environ.get('ERP_TOKEN','')
        if len(key)<32: raise HTTPException(503,'ERP credential missing')
        if not authorization or not hmac.compare_digest(authorization.encode('utf-8'),('Bearer '+key).encode('utf-8')): raise HTTPException(401,'ERP authorization failed')
    @app.get('/health',dependencies=[Depends(auth)])
    def health():
        try: check_db()
        except Exception: raise HTTPException(503,'ERP database unavailable') from None
        return {'status':'ok','service':'mock-erp-v1','database':'MySQL readonly teaching'}
    @app.post('/v1/query',dependencies=[Depends(auth)])
    def query(q:Query):
        try: plan=server.validate(q.tool,q.arguments)
        except (ValueError,TypeError,KeyError): raise HTTPException(422,'invalid ERP tool or parameters') from None
        if plan['arguments']!=q.arguments: raise HTTPException(422,'noncanonical ERP arguments')
        try: result=execute(plan['tool'],plan['arguments'])
        except ValueError: raise HTTPException(404,'ERP record not found') from None
        except Exception: raise HTTPException(503,'ERP database unavailable') from None
        return dict(tool=plan['tool'],arguments=plan['arguments'],result=result,source=SOURCES[plan['tool']],teaching=True)
    return app
app=create_app()
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='0.0.0.0',port=8000,workers=1)
