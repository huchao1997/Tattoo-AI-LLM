# -*- coding: utf-8 -*-
"""第50课：MCP只读企业工具服务。stdio协议；stdout仅供协议使用。"""
import argparse
import asyncio
import json
import lesson59_erp_client as erp
from pathlib import Path
import lesson47_order_agent_v1_1 as agent
import lesson44_sqlite_database as db

TOOLS = {'get_stock': '查询单个教学产品库存', 'get_price': '查询单个教学产品每盒单价',
         'get_quote': '计算单个教学产品理论采购总金额及库存缺口', 'get_order': '查询单个教学历史订单'}
SCHEMAS = {name: agent.schema.object_schema(agent.PARAMETERS[name]) for name in TOOLS}
SOURCES = erp.SOURCES


def validate(name, arguments):
    if name not in TOOLS:
        raise ValueError('未授权工具')
    return agent.canonical(agent.parse_and_check(json.dumps({'tool':name,'arguments':arguments},ensure_ascii=True)))


def execute(name, arguments, database):
    """服务端独立验证，不信任客户端；只读，不执行任意SQL。"""
    plan=validate(name,arguments); a=plan['arguments']
    obj=erp.query(plan)
    # Reuse the response validator; never trust a successful HTTP status alone.
    from lesson50_mcp_agent import decode_result
    from types import SimpleNamespace
    try: return decode_result(SimpleNamespace(isError=False,content=[SimpleNamespace(type='text',text=json.dumps(obj))]),plan)
    except Exception: raise erp.ERPUnavailable('invalid ERP response') from None


async def serve(database):
    import mcp.types as types
    from mcp.server.lowlevel import Server, NotificationOptions
    from mcp.server.models import InitializationOptions
    from mcp.server.stdio import stdio_server
    server=Server('tattoo-teaching-readonly')
    @server.list_tools()
    async def list_tools():
        return [types.Tool(name=n,description=description,inputSchema=SCHEMAS[n]) for n,description in TOOLS.items()]
    @server.call_tool()
    async def call_tool(name,arguments):
        try:
            result=execute(name,arguments,database)
            return [types.TextContent(type='text',text=json.dumps(result,ensure_ascii=False))]
        except erp.ERPUnavailable:
            return [types.TextContent(type='text',text='{"error":"erp_unavailable"}')]
        except (ValueError,TypeError,KeyError):
            raise ValueError('业务参数无效、记录不存在或数据不完整') from None
        except Exception:
            raise RuntimeError('数据库读取失败') from None
    async with stdio_server() as (read,write):
        await server.run(read,write,InitializationOptions(server_name='tattoo-teaching-readonly',server_version='1.0.0',capabilities=server.get_capabilities(notification_options=NotificationOptions(),experimental_capabilities={})))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',type=Path,default=db.DEFAULT_DB)
    args=parser.parse_args()
    asyncio.run(serve(args.database.resolve()))
