#!/usr/bin/env python3
import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "sk-openclaw-local")
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "nemotron-3-nano-omni")
DEFAULT_PROMPT = "Explain in one short paragraph what vLLM is."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark a local vLLM OpenAI-compatible chat completions endpoint."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="Bearer token for the endpoint")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name to send in the request body")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt sent with every request")
    parser.add_argument("--requests", type=int, default=20, help="Total number of requests to send")
    parser.add_argument("--concurrency", type=int, default=4, help="Number of in-flight requests")
    parser.add_argument("--max-tokens", type=int, default=128, help="max_tokens value for each request")
    parser.add_argument("--temperature", type=float, default=0.2, help="temperature value for each request")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-request timeout in seconds")
    return parser.parse_args()


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * pct
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return values[lower]
    fraction = rank - lower
    return values[lower] + (values[upper] - values[lower]) * fraction


def make_payload(args: argparse.Namespace) -> bytes:
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "return_token_ids": True,
    }
    return json.dumps(payload).encode("utf-8")


def run_request(base_url: str, api_key: str, payload: bytes, timeout: float) -> dict:
    started = time.perf_counter()
    request = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            parsed = json.loads(body.decode("utf-8"))
            usage = parsed.get("usage") or {}
            completion_tokens = usage.get("completion_tokens")
            prompt_tokens = usage.get("prompt_tokens")
            total_tokens = usage.get("total_tokens")

            if completion_tokens is None:
                completion_tokens = count_completion_token_ids(parsed)
            if prompt_tokens is None:
                prompt_tokens = len(parsed.get("prompt_token_ids") or [])
            if total_tokens is None:
                total_tokens = prompt_tokens + completion_tokens

            return {
                "ok": True,
                "latency": time.perf_counter() - started,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {
            "ok": False,
            "latency": time.perf_counter() - started,
            "error": f"HTTP {exc.code}: {body}",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "latency": time.perf_counter() - started,
            "error": str(exc),
        }


def count_completion_token_ids(parsed: dict) -> int:
    choices = parsed.get("choices") or []
    if not choices:
        return 0

    token_ids = choices[0].get("token_ids") or []
    return len(token_ids) if isinstance(token_ids, list) else 0


def print_summary(results: list[dict], wall_time: float) -> None:
    successes = [result for result in results if result["ok"]]
    failures = [result for result in results if not result["ok"]]
    latencies = sorted(result["latency"] for result in successes)
    prompt_tokens = [result.get("prompt_tokens", 0) for result in successes]
    completion_tokens = [result.get("completion_tokens", 0) for result in successes]
    total_request_tokens = [result.get("total_tokens", 0) for result in successes]
    completion_speed = [
        result.get("completion_tokens", 0) / result["latency"]
        for result in successes
        if result["latency"] > 0
    ]
    total_speed = [
        result.get("total_tokens", 0) / result["latency"]
        for result in successes
        if result["latency"] > 0
    ]
    total_completion_tokens = sum(result.get("completion_tokens", 0) for result in successes)
    total_tokens = sum(result.get("total_tokens", 0) for result in successes)
    total_prompt_tokens = sum(prompt_tokens)

    print(f"Total requests:     {len(results)}")
    print(f"Successful:         {len(successes)}")
    print(f"Failed:             {len(failures)}")
    print(f"Wall time:          {wall_time:.2f}s")
    print(f"Completed req/sec:  {len(successes) / wall_time:.2f}")

    if successes:
        print(f"Latency avg:        {statistics.fmean(latencies):.3f}s")
        print(f"Latency p50:        {percentile(latencies, 0.50):.3f}s")
        print(f"Latency p95:        {percentile(latencies, 0.95):.3f}s")
        print(f"Latency p99:        {percentile(latencies, 0.99):.3f}s")
        print(f"Prompt tokens:      total={total_prompt_tokens} avg={statistics.fmean(prompt_tokens):.2f}")
        print(f"Completion tokens:  total={total_completion_tokens} avg={statistics.fmean(completion_tokens):.2f}")
        print(f"Total tokens:       total={total_tokens} avg={statistics.fmean(total_request_tokens):.2f}")
        print()
        print("System throughput (across all concurrent requests):")
        print(f"  Completion tok/s: {total_completion_tokens / wall_time:.2f}")
        print(f"  Total tok/s:      {total_tokens / wall_time:.2f}")
        print()
        print("Per-request speed (completion tokens / request latency):")
        print(f"  Avg completion tok/s: {statistics.fmean(completion_speed):.2f}")
        print(f"  P50 completion tok/s: {percentile(sorted(completion_speed), 0.50):.2f}")
        print(f"  P95 completion tok/s: {percentile(sorted(completion_speed), 0.95):.2f}")
        print(f"  Avg total tok/s:      {statistics.fmean(total_speed):.2f}")

    if failures:
        print("\nSample errors:")
        for failure in failures[:3]:
            print(f"- {failure['error']}")


def main() -> int:
    args = parse_args()
    if args.requests <= 0:
        print("--requests must be > 0", file=sys.stderr)
        return 2
    if args.concurrency <= 0:
        print("--concurrency must be > 0", file=sys.stderr)
        return 2
    if args.max_tokens <= 0:
        print("--max-tokens must be > 0", file=sys.stderr)
        return 2

    payload = make_payload(args)
    started = time.perf_counter()
    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=min(args.concurrency, args.requests)) as executor:
        futures = [
            executor.submit(run_request, args.base_url, args.api_key, payload, args.timeout)
            for _ in range(args.requests)
        ]
        for future in as_completed(futures):
            results.append(future.result())

    wall_time = time.perf_counter() - started
    print_summary(results, wall_time)
    return 0 if results and all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
