"""保留镜像内 simulate.py 的任务、HTTP 请求、SSE 和原始记录，补充线上请求体与会话计时。"""

import asyncio
import hashlib
import os
import sys
import time
from array import array
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import aiohttp

sys.path.insert(0, str(Path(os.environ["SGLANG_SOURCE"]) / "benchmark" / "agentic-rollout"))
import simulate as native


rollout = ContextVar("rollout", default=None)
question = ContextVar("question")
generating = ContextVar("generating", default=None)
original_conversation = native.conversation
original_generate = native.generate
original_tokens = native.synthetic_tokens
KEEPALIVE = 1.5
SOCK_READ = 300


def synthetic_tokens(*args):
    chunk = original_tokens(*args)
    ids = array("I", chunk)
    assert ids.itemsize == 4
    if sys.byteorder != "little":
        ids.byteswap()
    question.set(hashlib.sha256(ids).hexdigest())
    return chunk


async def sleep(seconds):
    await asyncio.sleep(seconds)
    state = rollout.get()
    # conversation 的首次 sleep 就是 start_spread，返回后即开始会话生命周期。
    if state is not None and state["started_at"] is None:
        state["started_at"] = time.time()


async def conversation(http, tokenizer, args, info, slot, semaphore, requests, sessions):
    state = dict(conversation=slot, mode=args.mode, started_at=None, error=None)
    token = rollout.set(state)
    try:
        return await original_conversation(http, tokenizer, args, info, slot, semaphore, requests, sessions)
    except BaseException as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        state["finished_at"] = time.time()
        rollout.reset(token)
        with (args.output_dir / "rollouts.jsonl").open("a") as file:
            native.record(file, state)


async def generate(http, url, payload, row, incremental, dp_size=None):
    row.update(send_input_ids=len(payload["input_ids"]), sent_body_bytes=0,
               question_sha256=question.get())
    token = generating.set(row)
    try:
        return await original_generate(http, url, payload, row, incremental, dp_size)
    finally:
        generating.reset(token)


async def count_chunk(session, context, params):
    # aiohttp 在发送已编码的数据时触发；直接计量发送的字节，避免二次编码长历史。
    row = generating.get()
    if row is not None:
        row["sent_body_bytes"] += len(params.chunk)


def client_session(**kwargs):
    if "connector" in kwargs:
        trace = aiohttp.TraceConfig()
        trace.on_request_chunk_sent.append(count_chunk)
        kwargs["trace_configs"] = [trace]
        kwargs["timeout"] = aiohttp.ClientTimeout(total=kwargs["timeout"].total, sock_read=SOCK_READ)
    return aiohttp.ClientSession(**kwargs)


def tcp_connector(**kwargs):
    return aiohttp.TCPConnector(keepalive_timeout=KEEPALIVE, **kwargs)


def main():
    from transformers import AutoTokenizer

    args = native.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=args.trust_remote_code)
    native.conversation = conversation
    native.generate = generate
    native.synthetic_tokens = synthetic_tokens
    # 只替换 simulate 自身的命名空间，保留 TaskGroup 的异常与取消传播。
    native.asyncio = SimpleNamespace(**vars(asyncio))
    native.asyncio.sleep = sleep
    native.aiohttp = SimpleNamespace(**vars(aiohttp))
    native.aiohttp.ClientSession = client_session
    native.aiohttp.TCPConnector = tcp_connector
    try:
        asyncio.run(native.run(args, tokenizer))
    finally:
        if (args.output_dir / "manifest.json").is_file():
            native.write_json(args.output_dir / "audit.json", dict(
                native_script=str(native.__file__), native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                keepalive_timeout_s=KEEPALIVE, generation_timeout_s=args.timeout, sock_read_timeout_s=SOCK_READ,
                tcp_connection_limit=0, question_sha256_encoding="little-endian uint32",
                sent_body_bytes="aiohttp on_request_chunk_sent JSON entity bytes",
                rollout_window="after start_spread until conversation returns, including ordinary session open and close",
            ))


if __name__ == "__main__":
    main()
