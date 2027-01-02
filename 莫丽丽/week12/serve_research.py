"""在 code 目录运行 python serve_research.py，然后打开打印的本地网址。"""
import argparse
import json
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server, WSGIServer

from multi_agent import research_workspace as ws
from multi_agent.research_export import render_export
from multi_agent.run_research import run_research
from tools.web_search import SearchError

PAGE = Path(__file__).resolve().parent / "multi_agent/page"
ASSETS = {"/":("research.html","text/html"),"/research/":("research.html","text/html"),
          "/research.css":("research.css","text/css"),"/research.js":("research.js","application/javascript")}


def application(env, start_response):
    path, method = env["PATH_INFO"], env["REQUEST_METHOD"]
    def send(value, status="200 OK", mime="application/json", headers=()):
        body = value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False).encode()
        start_response(status,[("Content-Type",mime),("Content-Length",str(len(body))),("Cache-Control","no-store"),*headers])
        return [body]
    try:
        if method=="GET":
            if path in ASSETS:
                name,mime=ASSETS[path]
                return send((PAGE/name).read_bytes(),mime=mime+"; charset=utf-8")
            args=parse_qs(env.get("QUERY_STRING",""))
            project=args.get("project",["example"])[0]
            if path=="/api/projects":
                return send(ws.projects())
            if path=="/api/history":
                return send(ws.history(project))
            if path=="/api/example":
                return send(json.loads(ws.SAMPLE.read_bytes()))
            if path in ("/api/version","/api/export"):
                snap=ws.read(project,int(args.get("version",[0])[0]))
                if path=="/api/version":
                    return send(snap)
                fmt=args.get("format",["md"])[0]
                types={"md":"text/markdown; charset=utf-8","docx":"application/vnd.openxmlformats-officedocument.wordprocessingml.document","json":"application/json"}
                if fmt not in types:
                    raise ValueError("不支持该格式")
                data=snap["report"]
                body=json.dumps(data,ensure_ascii=False,indent=2).encode() if fmt=="json" else render_export(data,fmt)
                return send(body,mime=types[fmt],headers=[("Content-Disposition",f'attachment; filename="research-v{snap["version"]}.{fmt}"')])
        if method=="POST" and path in ("/api/plan","/api/run","/api/refine","/api/summary","/api/review","/api/research"):
            if env.get("CONTENT_TYPE","").split(";")[0]!="application/json":
                return send({"error":"请使用 JSON 请求"},"415 Unsupported Media Type")
            n=int(env.get("CONTENT_LENGTH") or 0)
            if not 0<n<=200000:
                raise ValueError("请求大小无效")
            payload=json.loads(env["wsgi.input"].read(n))
            if not isinstance(payload,dict):
                raise ValueError("请求需要 JSON 对象")
            if path=="/api/research":
                return send(run_research(payload.get("question","")))
            return send(ws.handle(path.split("/")[-1],payload))
        return send({"error":"找不到资源"},"404 Not Found")
    except ws.Conflict as exc:
        return send({"error":str(exc)},"409 Conflict")
    except (ValueError,SearchError) as exc:
        return send({"error":str(exc)[:500]},"400 Bad Request")
    except KeyError:
        return send({"error":"记录或必填字段不存在"},"404 Not Found")
    except ModuleNotFoundError:
        return send({"error":"启动服务的 Python 环境缺少依赖，请安装 requirements.txt。"},"502 Bad Gateway")
    except Exception as exc:
        msg="请检查模型密钥和连接。" if type(exc).__name__ in ("LLMConfigError","AuthenticationError","APIConnectionError") else "操作未完成，可查看原版本后重试。"
        return send({"error":f"{msg}（{type(exc).__name__}）"},"502 Bad Gateway")


class LocalServer(ThreadingMixIn, WSGIServer):
    daemon_threads=True


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="市场研究工作台")
    parser.add_argument("--port",type=int,default=8012)
    args=parser.parse_args()
    ws.initialize()
    with make_server("127.0.0.1",args.port,application,server_class=LocalServer) as server:
        print(f"http://127.0.0.1:{server.server_port}/research/",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
