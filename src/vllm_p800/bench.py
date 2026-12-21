"""End-to-end serving benchmark for the Kunlun P800 vLLM stack.

Measures the metrics a serving user cares about against an OpenAI-compatible
endpoint: time to first token (TTFT), time per output token (TPOT), end-to-end
latency and output throughput, at one or more concurrency levels.

Prompts are built to an exact token length with the model's own tokenizer, so
runs are comparable across models and machines.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field

DEFAULT_BASE_URL = "http://127.0.0.1:8356"
FILLER = (
    "The Kunlun P800 accelerator executes dense and sparse tensor operations "
    "through the XPU runtime. "
)


@dataclass
class RequestResult:
    ttft: float
    e2e: float
    output_tokens: int
    itls: list[float] = field(default_factory=list)

    @property
    def tpot(self) -> float | None:
        if self.output_tokens < 2:
            return None
        return (self.e2e - self.ttft) / (self.output_tokens - 1)


def build_prompt(tokenizer, input_len: int, salt: str = "") -> str:
    """Return a prompt that tokenizes to exactly ``input_len`` tokens.

    ``salt`` replaces the leading tokens so each request has a distinct
    prefix. Without it vLLM's prefix cache answers repeated prompts from the
    KV cache, and TTFT measures a cache hit rather than a prefill.
    """
    text = FILLER
    while len(tokenizer(text)["input_ids"]) < input_len:
        text += FILLER
    ids = tokenizer(text)["input_ids"][:input_len]
    if salt:
        head = tokenizer(salt, add_special_tokens=False)["input_ids"][:16]
        ids = head + ids[len(head) :]
    return tokenizer.decode(ids)


XPU_ROW_RE = re.compile(
    r"(?P<temp>\d+)C.*?(?P<power>\d+)W\s*/\s*(?P<cap>\d+)W.*?"
    r"(?P<mem>\d+)MiB\s*/\s*(?P<mem_total>\d+)MiB.*?(?P<util>\d+)%"
)


class XpuSampler:
    """Record xpu-smi samples (temperature, power, memory, utilisation) to CSV."""

    COLUMNS = [
        "ts",
        "temp_c",
        "power_w",
        "power_cap_w",
        "mem_mib",
        "mem_total_mib",
        "util_pct",
    ]

    def __init__(self, path: str, interval: float = 1.0) -> None:
        self.path = path
        self.interval = interval
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._fh = None

    def __enter__(self) -> "XpuSampler":
        self._fh = open(self.path, "w", newline="", encoding="utf-8")
        writer = csv.writer(self._fh)
        writer.writerow(self.COLUMNS)
        self._proc = subprocess.Popen(
            ["xpu-smi", "-l", str(int(self.interval))],
            stdout=subprocess.PIPE,
            text=True,
        )
        self._thread = threading.Thread(target=self._pump, args=(writer,), daemon=True)
        self._thread.start()
        return self

    def _pump(self, writer) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            match = XPU_ROW_RE.search(line)
            if not match:
                continue
            writer.writerow(
                [
                    time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    match["temp"],
                    match["power"],
                    match["cap"],
                    match["mem"],
                    match["mem_total"],
                    match["util"],
                ]
            )
            self._fh.flush()

    def __exit__(self, *exc_info) -> bool:
        if self._proc is not None:
            self._proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._fh is not None:
            self._fh.close()
        return False


async def one_request(
    session, url: str, model: str, prompt: str, max_tokens: int, timeout: float
) -> RequestResult:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    last = start
    ttft: float | None = None
    itls: list[float] = []
    output_tokens = 0

    async with session.post(url, json=payload, timeout=timeout) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            now = time.perf_counter()
            choices = chunk.get("choices") or []
            if choices and (choices[0].get("delta") or {}).get("content"):
                if ttft is None:
                    ttft = now - start
                else:
                    itls.append(now - last)
                last = now
            usage = chunk.get("usage")
            if usage:
                output_tokens = usage.get("completion_tokens") or output_tokens

    e2e = time.perf_counter() - start
    if ttft is None:
        ttft = e2e
    return RequestResult(ttft=ttft, e2e=e2e, output_tokens=output_tokens, itls=itls)


async def run_level(
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    concurrency: int,
    num_requests: int,
    warmup: int,
    timeout: float,
) -> dict:
    import aiohttp

    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    semaphore = asyncio.Semaphore(concurrency)

    async with aiohttp.ClientSession() as session:

        async def guarded(prompt: str) -> RequestResult:
            async with semaphore:
                return await one_request(session, url, model, prompt, max_tokens, timeout)

        for i in range(warmup):
            await guarded(prompts[i % len(prompts)])

        started = time.perf_counter()
        results = await asyncio.gather(
            *(guarded(prompts[(warmup + i) % len(prompts)]) for i in range(num_requests))
        )
        wall = time.perf_counter() - started

    return summarize(concurrency, results, wall)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p90": _percentile(values, 0.90),
        "p99": _percentile(values, 0.99),
    }


def summarize(concurrency: int, results: list[RequestResult], wall: float) -> dict:
    ttfts = [r.ttft for r in results]
    tpots = [r.tpot for r in results if r.tpot is not None]
    e2es = [r.e2e for r in results]
    itls = [x for r in results for x in r.itls]
    total_tokens = sum(r.output_tokens for r in results)
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "wall_seconds": wall,
        "output_tokens": total_tokens,
        "output_tokens_per_second": total_tokens / wall if wall else 0.0,
        "requests_per_second": len(results) / wall if wall else 0.0,
        "ttft_seconds": _stats(ttfts),
        "tpot_seconds": _stats(tpots),
        "e2e_seconds": _stats(e2es),
        "itl_seconds": _stats(itls),
    }


def print_table(levels: list[dict]) -> None:
    header = (
        f"{'conc':>5}{'reqs':>6}{'out tok/s':>11}"
        f"{'TTFT p50':>10}{'TTFT p99':>10}{'TPOT p50':>10}{'TPOT p99':>10}{'E2E p50':>9}"
    )
    print(header)
    print("-" * len(header))
    for lv in levels:
        print(
            f"{lv['concurrency']:>5}{lv['requests']:>6}"
            f"{lv['output_tokens_per_second']:>11.1f}"
            f"{lv['ttft_seconds']['median']:>10.3f}{lv['ttft_seconds']['p99']:>10.3f}"
            f"{lv['tpot_seconds']['median']:>10.4f}{lv['tpot_seconds']['p99']:>10.4f}"
            f"{lv['e2e_seconds']['median']:>9.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="vLLM serving benchmark")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--tokenizer", help="tokenizer path (defaults to --model)")
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--concurrency", default="1,4,8")
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--out", help="write the raw results to this JSON file")
    parser.add_argument(
        "--unique-prompts",
        action="store_true",
        help="give every request a distinct prefix so prefix caching cannot hide prefill cost",
    )
    parser.add_argument("--xpu-sample", help="record xpu-smi samples to this CSV file")
    parser.add_argument("--note", default="", help="free-form test conditions")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    total = args.num_requests + args.warmup
    if args.unique_prompts:
        prompts = [
            build_prompt(tokenizer, args.input_len, salt=f"request {i}: ")
            for i in range(total)
        ]
    else:
        prompts = [build_prompt(tokenizer, args.input_len)] * total
    actual_input_len = len(tokenizer(prompts[-1])["input_ids"])

    levels = []
    sampler = XpuSampler(args.xpu_sample) if args.xpu_sample else None
    if sampler:
        sampler.__enter__()
    try:
        for concurrency in [int(c) for c in args.concurrency.split(",") if c.strip()]:
            print(f"[bench] concurrency={concurrency} ...", flush=True)
            level = asyncio.run(
                run_level(
                    args.base_url,
                    args.model,
                    prompts,
                    args.output_len,
                    concurrency,
                    args.num_requests,
                    args.warmup,
                    args.timeout,
                )
            )
            levels.append(level)
    finally:
        if sampler:
            sampler.__exit__(None, None, None)

    print()
    print_table(levels)

    payload = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_url": args.base_url,
        "model": args.model,
        "tokenizer": args.tokenizer or args.model,
        "input_len": actual_input_len,
        "output_len": args.output_len,
        "num_requests": args.num_requests,
        "warmup": args.warmup,
        "unique_prompts": args.unique_prompts,
        "xpu_samples": args.xpu_sample,
        "note": args.note,
        "levels": levels,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        print(f"\n[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
