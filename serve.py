"""Local-only replay browser with optional live inference on user-supplied evidence."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from tasks import CASES, ROOT, messages, source

FILES={"/":("index.html","text/html"), "/index.html":("index.html","text/html"),
       "/style.css":("style.css","text/css"),"/demo.js":("demo.js","text/javascript"),
       "/mark.svg":("mark.svg","image/svg+xml"),
       "/data/english.json":("data/english.json","application/json"),
       "/results/online.json":("results/online.json","application/json"),
       "/results/serving.json":("results/serving.json","application/json"),
       "/results/prefix.json":("results/prefix.json","application/json"),
       "/results/paired.json":("results/paired.json","application/json"),
       "/results/demo.json":("results/demo.json","application/json"),
       "/results/note-review.json":("results/note-review.json","application/json")}
extra_path = ROOT / "experiments/data/fresh.jsonl"
by_id={c["id"]:c for c in CASES}
for line in extra_path.read_text(encoding="utf8").splitlines():
    extra = json.loads(line)
    by_id[extra["id"]] = extra


class GraphEngine:
    """Reuse the speed study's FP16 decode graphs for one request at a time."""
    def __init__(self, engine):
        from experiments.replay import GraphModel
        self.tokenizer = engine.tokenizer
        self.encode = engine.encode
        self.eos = engine.eos
        self.target = GraphModel(engine.target, False)
        self.draft = GraphModel(engine.draft, True) if engine.draft is not None else None

    def generate(self, chat, limit):
        from experiments.replay import Cursor
        from experiments.variants import generate
        return generate(self, chat, limit, window=1, cache_type=Cursor)


def start(port, engine=None, mode=None, open_browser=False):
    lock=Lock()
    class Handler(BaseHTTPRequestHandler):
        def send(self,code,data,mime="application/json"):
            self.send_response(code)
            self.send_header("Content-Type",mime+"; charset=utf-8")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def reply(self,code,obj):
            self.send(code,json.dumps(obj,ensure_ascii=False).encode())

        def do_GET(self):
            path=urlsplit(self.path).path
            if path=="/api/status":
                return self.reply(200,{"live":engine is not None,"mode":mode})
            if path not in FILES:
                return self.reply(404,{"error":"Unknown path"})
            name,mime=FILES[path]
            self.send(200,(ROOT/name).read_bytes(),mime)

        def do_POST(self):
            if self.path!="/api/ask" or engine is None:
                return self.reply(404,{"error":"Live inference is disabled"})
            # The local page is the only browser origin allowed to submit requests.
            origin=self.headers.get("Origin")
            if origin and origin!=f"http://127.0.0.1:{self.server.server_port}":
                return self.reply(403,{"error":"Invalid origin"})
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=24000:
                    return self.reply(400,{"error":"Expected a short JSON request"})
                req=json.loads(self.rfile.read(size))
                case=by_id[req["id"]]
                question=req.get("question","").strip()
                evidence=req.get("evidence",case["evidence"]).strip()
                if len(question)>500 or not 0<len(evidence)<=4000:
                    return self.reply(400,{"error":"Limit: 500 question characters, 4000 evidence characters."})
                custom=evidence!=case["evidence"] or bool(question) and question!=case["question"]
                if req.get("language") == "en":
                    chat=[{"role":"system","content":"Answer briefly in English using only the supplied evidence. Say when it is insufficient."},
                          {"role":"user","content":f"Evidence\n{evidence}\n\nQuestion\n{question or case['question']}"}]
                elif custom:
                    chat=[{"role":"system","content":"仅根据所给资料用中文简洁回答。资料不足就明确说明。"},
                          {"role":"user","content":f"资料：\n{evidence}\n问题：{question or case['question']}"}]
                else:
                    chat=messages(case)
                with lock:
                    r=engine.generate(chat,limit=128)
                self.reply(200,{"answer":engine.tokenizer.decode(r.ids,skip_special_tokens=True),
                                "latency_ms":round(r.latency_ms),"tokens":len(r.ids),
                                "source":source(case) if evidence==case["evidence"] else None})
            except (AttributeError,KeyError,TypeError,ValueError) as exc:
                self.reply(400,{"error":str(exc)})
    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    url=f"http://127.0.0.1:{server.server_port}"
    print(url,flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    server.serve_forever()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--models",type=Path,help="Enable CUDA inference using this directory")
    p.add_argument("--precision",choices=["fp16","nf4"],default="fp16")
    p.add_argument("--draft",action="store_true")
    p.add_argument("--graphs",action="store_true",
                   help="Use FP16 CUDA graph replay (512 cached positions, K=1 with --draft)")
    p.add_argument("--open",action="store_true",help="Open the local page when the model is ready")
    a=p.parse_args()
    if a.graphs and (not a.models or a.precision!="fp16"):
        p.error("--graphs requires --models and --precision fp16")
    model=None
    mode=None
    if a.models:
        from engine import Engine
        model=Engine(a.models,a.precision,a.draft)
        mode=a.precision+("-draft" if a.draft else "-solo")
        if a.graphs:
            model=GraphEngine(model)
            mode="v7" if a.draft else "solo_graph"
    start(a.port,model,mode,a.open)
