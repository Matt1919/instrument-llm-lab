"""Fetch only the files used for inference. Verify the LFS digest before use."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from urllib.parse import quote

import requests

MODELS = {
    "target": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "draft": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "merges.txt", "vocab.json", "model.safetensors")


def fetch_one(name, root):
    repo, rev = MODELS[name]
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    api = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", timeout=35)
    api.raise_for_status()
    entries = {entry["rfilename"]: entry for entry in api.json()["siblings"]}
    for filename in FILES:
        path = dest / filename
        expected = entries[filename]["size"]
        def valid(candidate):
            if not candidate.exists() or candidate.stat().st_size != expected:
                return False
            if "lfs" in entries[filename]:
                with candidate.open("rb") as fp:
                    return file_digest(fp, "sha256").hexdigest() == entries[filename]["lfs"]["sha256"]
            from hashlib import sha1
            return sha1(f"blob {expected}\0".encode() + candidate.read_bytes()).hexdigest() == entries[filename]["blobId"]
        if valid(path):
            continue
        temp = path.with_suffix(path.suffix + ".part")
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{quote(filename)}?download=true"
        print(f"{name}: downloading {filename} ({expected:,} bytes)", flush=True)
        with requests.get(url, stream=True, timeout=(25, 120)) as response:
            response.raise_for_status()
            with temp.open("wb") as output:
                for block in response.iter_content(4 * 1024 * 1024):
                    output.write(block)
        if not valid(temp):
            raise ValueError(f"Unexpected content: {temp}")
        temp.replace(path)
    print(f"{name}: verified {repo}@{rev}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name: fetch_one(name, root), MODELS))
