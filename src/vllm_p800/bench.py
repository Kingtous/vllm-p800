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
import json
import statistics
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


def build_prompt(tokenizer, input_len: int) -> str:
    """Return a prompt that tokenizes to exactly ``input_len`` tokens."""
    text = FILLER
    while len(tokenizer(text)["input_ids"]) < input_len:
        text += FILLER
    ids = tokenizer(text)["input_ids"][:input_len]
    return tokenizer.decode(ids)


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
    prompt: str,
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

        async def guarded() -> RequestResult:
            async with semaphore:
                return await one_request(session, url, model, prompt, max_tokens, timeout)

        for _ in range(warmup):
            await guarded()

        started = time.perf_counter()
        results = await asyncio.gather(*(guarded() for _ in range(num_requests)))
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
    parser.add_argument("--note", default="", help="free-form test conditions")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    prompt = build_prompt(tokenizer, args.input_len)
    actual_input_len = len(tokenizer(prompt)["input_ids"])

    levels = []
    for concurrency in [int(c) for c in args.concurrency.split(",") if c.strip()]:
        print(f"[bench] concurrency={concurrency} ...", flush=True)
        level = asyncio.run(
            run_level(
                args.base_url,
                args.model,
                prompt,
                args.output_len,
                concurrency,
                args.num_requests,
                args.warmup,
                args.timeout,
            )
        )
        levels.append(level)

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
