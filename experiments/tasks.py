import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = [json.loads(line) for line in (ROOT/"data/cases.jsonl").read_text(encoding="utf-8").splitlines()]
URLS = json.loads((ROOT/"data/source-urls.json").read_text(encoding="utf-8"))
SYSTEM = ("你是仪器手册编辑。仅根据提供的英文证据卡回答中文问题。只输出一个 JSON 对象，"
          "键名与给出的清单完全一致。数量用 JSON 数字，单位已在键名中；判断用 true 或 false；"
          "资料未给出的值写 null。保留型号和命令原文。")


def messages(case):
    fields = list(case["gold"])
    if case["kind"] == "record":
        fields.append("note_zh")
    content = (f"证据 [{case['doc']} PDF p.{case['page']}]\n{case['evidence']}\n\n"
               f"问题：{case['question']}\nJSON 键名：{', '.join(fields)}")
    if case["kind"] == "record":
        content += "\nnote_zh 为一条简短的中文修订说明。"
    return [
        {"role":"system","content":SYSTEM},
        {"role":"user","content":"格式示例。证据：虚构的 M0 缓冲区能存 2,000 条，无无线模块。问题：填写容量、是否有无线及未知采购日期。JSON 键名：capacity, wireless, date"},
        {"role":"assistant","content":'{"capacity":2000,"wireless":false,"date":null}'},
        {"role":"user","content":content},
    ]


def equal(actual, expected):
    if isinstance(expected, bool) or expected is None:
        return actual is expected
    if isinstance(expected, (int, float)):
        return type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9)
    return type(actual) is str and actual.strip().casefold() == expected.casefold()


def evaluate(case, answer):
    clean = answer.strip()
    fenced = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", clean, flags=re.S | re.I)
    if fenced:
        clean = fenced[1]
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)
    try:
        obj = json.loads(clean, object_pairs_hook=unique)
    except (ValueError, TypeError):
        obj = None
    valid = isinstance(obj, dict)
    obj = obj if valid else {}
    results = {k: k in obj and equal(obj[k], v) for k,v in case["gold"].items()}
    expected_keys = set(results)
    note_ok = True
    if case["kind"] == "record":
        expected_keys.add("note_zh")
        note_ok = isinstance(obj.get("note_zh"),str) and bool(re.search(r"[\u3400-\u9fff]",obj["note_zh"]))
    return {"json_object":valid, "fields":results, "exact":all(results.values()) and
            set(obj)==expected_keys and note_ok, "note_present":note_ok}


def source(case):
    return URLS[case["doc"]]+"#page="+str(case["page"])
