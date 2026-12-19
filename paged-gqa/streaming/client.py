"""Send an archived request without installing PyTorch or downloading weights."""

import argparse
import json
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter


def main(args):
    trace = Path(__file__).resolve().parents[2] / "online" / "http.jsonl"
    with trace.open(encoding="utf8") as f:
        header = json.loads(next(f))
    job = header["jobs"][args.key]
    client = HTTPConnection("127.0.0.1", args.port, timeout=90)
    try:
        body = json.dumps(dict(ids=job["ids"], limit=job["limit"]))
        start = perf_counter()
        client.request("POST", "/generate", body, {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        tokens = []
        while True:
            token, done, _ = json.loads(response.readline())
            tokens.append(token)
            print(f"{(perf_counter() - start) * 1000:8.2f} ms   {token}", flush=True)
            if done:
                break
        if tokens != header["oracle"][args.key]:
            raise RuntimeError("output differs from the archived tokens")
        print("Exact match")
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", default="R07")
    parser.add_argument("--port", type=int, default=8080)
    main(parser.parse_args())
