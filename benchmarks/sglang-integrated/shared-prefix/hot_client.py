"""热缓存轮使用原 GSP 组序，替换问题；可在发压前核验上一次的完整提示序列。"""
import collections
import json
import os
import random
from pathlib import Path

import client
from sglang.benchmark.datasets.common import gen_prompt

native_dataset = client.native_dataset


def hot_dataset(args, tokenizer, model_id=None):
    rows = native_dataset(args, tokenizer, model_id)
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row.prompt[:1500]].append(row.prompt)
    assert len(groups) == 16 and all(len(group) == 20 for group in groups.values())
    prefixes = {
        key: os.path.commonprefix(group).rsplit("\n\n", 1)[0] + "\n\n"
        for key, group in groups.items()
    }
    pairs = []
    state = random.getstate()
    random.seed(int(os.environ["GSP_QUESTION_SEED"]))
    try:
        for row in rows:
            original = row.prompt
            prefix = prefixes[original[:1500]]
            assert len(prefix) >= 1500 and original.startswith(prefix)
            row.prompt = prefix + gen_prompt(tokenizer, 512)
            row.prompt_len = len(tokenizer.encode(row.prompt))
            row.text_prompt_len = row.prompt_len
            pairs.append(dict(prefix_sha256=client.digest(prefix),
                              cold_sha256=client.digest(original),
                              hot_sha256=client.digest(row.prompt)))
    finally:
        random.setstate(state)
    hashes = {p["hot_sha256"] for p in pairs}
    assert len(hashes) == 320 and hashes.isdisjoint(p["cold_sha256"] for p in pairs)
    if reference := os.environ.get("GSP_REFERENCE_PAIRS"):
        assert pairs == json.loads(Path(reference).read_text()), "热轮完整提示或组序不一致"
    for path in filter(None, os.environ.get("GSP_PREVIOUS_PAIRS", "").split(os.pathsep)):
        previous = json.loads(Path(path).read_text())
        assert [p["prefix_sha256"] for p in pairs] == [p["prefix_sha256"] for p in previous]
        assert hashes.isdisjoint(p["hot_sha256"] for p in previous), "热轮问题发生重复"
    with Path("prefix-pairing.json").open("x") as output:
        json.dump(pairs, output)
    return rows


if __name__ == "__main__":
    client.native_dataset = hot_dataset
    client.serving.get_dataset = client.dataset
    client.serving._record_server_prompt_len = client.record
    client.serving.ASYNC_REQUEST_FUNCS["sglang"] = client.request
    with Path("requests.jsonl").open("x", buffering=1) as client.log:
        client.serving.cli_main()
