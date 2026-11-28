"""向已启动的服务发送两条真实 8K 检索请求，按需在独立请求上采集 Q8 内核证据。"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import urllib.request
import uuid

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, help="可选，客户端和服务端均可见的新目录")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def post(path, payload):
        req = urllib.request.Request(args.url.rstrip("/") + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=360) as response:
            return response.read()

    def probe(code, position):
        start = encode("Warehouse ledger. Read the records and answer the question at the end.\n")
        filler = encode("Standard inventory entry. The scheduled shipment passed routine inspection.\n") * 1000
        record = encode(f"\nThe verification code for shipment Juniper is {code}.\n")
        end = encode("\nQuestion: What is the six-digit verification code for shipment Juniper?\nAnswer: The code is")
        ids = start + filler[:position] + record
        ids += filler[:8192-len(ids)-len(end)] + end
        assert len(ids) == 8192
        result = json.loads(post("/generate", dict(input_ids=ids, cache_salt=uuid.uuid4().hex,
                                sampling_params=dict(temperature=0, max_new_tokens=32))))
        assert result["meta_info"]["prompt_tokens"] == 8192 and result["meta_info"]["cached_tokens"] == 0
        assert code in result["text"], "8K 检索答案不符"

    probe("483921", 1800)
    probe("672854", 6100)
    print("两条 8192-token 请求均检索正确，缓存命中为 0")
    if args.trace_dir:
        folder = args.trace_dir.resolve()
        folder.mkdir()
        post("/start_profile", dict(output_dir=str(folder), profile_prefix="real8k",
                                    activities=["CPU", "GPU"], with_stack=False,
                                    record_shapes=False, merge_profiles=False))
        try:
            probe("672854", 6100)
        finally:
            post("/stop_profile", {})
        trace, = folder.glob("*TP-0-EP-0.trace.json.gz")
        with gzip.open(trace, "rt") as source:
            events = json.load(source)["traceEvents"]
        kernels = Counter(e["name"] for e in events if e.get("cat") == "kernel" and e.get("dur", 0) > 0
                          and "sparse_mla_q8kv8_prefill_kernel" in e["name"].lower())
        assert kernels, "8K 窗口未确认 Q8 GPU 内核"
        print("TP0 Q8 内核调用数", sum(kernels.values()))


if __name__ == "__main__":
    main()
