"""Loopback HTTP streaming with one model worker, independent open-loop client threads."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter_ns as now, sleep


@dataclass
class Job:
    key: str
    ids: list
    limit: int
    tokens: list = field(default_factory=list)
    events: Queue = field(default_factory=Queue)
    cancelled: Event = field(default_factory=Event)
    queued: int = 0
    admitted: int = 0

    def emit(self, token, done):
        self.events.put((token, done))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/generate":
            self.send_error(404)
            return
        self.connection.settimeout(60)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size < 65536:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            ids, limit = data["ids"], data["limit"]
            if (type(limit) is not int or not 1 <= limit <= 512 or not isinstance(ids, list)
                    or not ids or len(ids)+limit-1 > 2048
                    or not all(type(x) is int and 0 <= x < 151936 for x in ids)):
                raise ValueError
        except (KeyError, ValueError, TypeError, RecursionError):
            self.send_error(400)
            return
        job = Job(str(id(self)), ids, limit)
        job.queued = now()
        try:
            self.server.inbox.put_nowait(job)
        except Full:
            self.send_error(503)
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            while True:
                token, done = job.events.get(timeout=90)
                event = [token, done, round((job.admitted-job.queued)/1e6, 4)]
                self.wfile.write(json.dumps(event).encode()+b"\n")
                if done:
                    return
        except (OSError, Empty):
            pass
        finally:
            job.cancelled.set()


class Server(ThreadingHTTPServer):
    request_queue_size = 32

    def __init__(self, engine, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.inbox = Queue(maxsize=128)
        self.halt = Event()
        self.engine = engine
        self.failure = None

    def work(self):
        while not self.halt.is_set():
            engine = self.engine
            for key, job in list(engine.active.items()):
                if job.cancelled.is_set():
                    engine.release(key)
            # Wait briefly only when idle. New work never depends on earlier replies.
            for _ in range(engine.free()):
                try:
                    job = self.inbox.get(timeout=0.01 if not engine.active else 0)
                except Empty:
                    break
                if not job.cancelled.is_set():
                    job.admitted = now()
                    engine.add(job)
            if engine.active:
                engine.step()

    def guarded(self):
        try:
            self.work()
        except Exception as exc:
            self.failure = exc
            for job in list(self.engine.active.values()):
                job.emit(None, True)

    def __enter__(self):
        self.worker = Thread(target=self.guarded, daemon=True)
        self.web = Thread(target=self.serve_forever, args=(0.02,), daemon=True)
        self.worker.start()
        self.web.start()
        return self

    def __exit__(self, *args):
        self.shutdown()
        self.halt.set()
        self.worker.join(timeout=30)
        self.server_close()
        if self.failure:
            raise self.failure
        if self.worker.is_alive():
            raise RuntimeError("Worker failed to stop")


def send(address, zero, offset, key, body):
    client = HTTPConnection(*address, timeout=90)
    sleep(max(0, (zero-now())/1e9+offset/1000))
    start = now()
    row = dict(key=key, offset=offset, sent=round((start-zero)/1e6, 4), times=[], tokens=[])
    try:
        client.request("POST", "/generate", body, {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        while True:
            line = response.readline()
            received = round((now()-start)/1e6, 4)
            if not line:
                raise ValueError("Incomplete stream")
            token, done, wait = json.loads(line)
            if token is None:
                raise ValueError("Engine failure")
            row["queue"] = wait
            row["times"].append(received)
            row["tokens"].append(token)
            if done:
                break
    except (OSError, ValueError) as exc:
        row["error"] = str(exc)
    finally:
        client.close()
    return row


def replay(address, jobs, offsets):
    bodies = [json.dumps(dict(ids=q["ids"], limit=q["limit"])).encode() for q in jobs]
    with ThreadPoolExecutor(max_workers=len(jobs)) as workers:
        zero = now()+30_000_000
        fs = [workers.submit(send, address, zero, t, q["key"], body)
              for t, q, body in zip(offsets, jobs, bodies, strict=True)]
        return [f.result() for f in fs]
