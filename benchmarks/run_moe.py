"""Send one private prompt to a local llama-server. Output contains measurements and hashes."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", type=Path, help="Local UTF-8 prompt file")
    parser.add_argument("--port", type=int, default=19365)
    parser.add_argument("--tokens", type=int, default=1792)
    parser.add_argument("--seed", type=int, default=72814)
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()
    prompt = args.prompt.read_text(encoding="utf-8-sig")
    request = dict(
        messages=[{"role": "user", "content": prompt}],
        cache_prompt=False,
        max_tokens=args.tokens,
        temperature=0,
        seed=args.seed,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": not args.no_thinking},
    )

    class LocalOnly(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    http = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly())
    req = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        json.dumps(request).encode(),
        {"Content-Type": "application/json"},
    )
    visible = hashlib.sha256()
    timings = {}
    first = finish = None
    start = time.monotonic()
    with http.open(req, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            block = json.loads(payload)
            if "error" in block:
                raise RuntimeError("Server returned an error during generation")
            timings = block.get("timings") or timings
            if block.get("choices"):
                choice = block["choices"][0]
                finish = choice.get("finish_reason") or finish
                content = choice.get("delta", {}).get("content")
                if content:
                    if first is None:
                        first = time.monotonic() - start
                    visible.update(content.encode("utf-8"))
    if not timings:
        raise RuntimeError("Server returned no timings")
    result = dict(
        seed=args.seed,
        stop=finish,
        thinking=not args.no_thinking,
        max_tokens=args.tokens,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        output_sha256=visible.hexdigest() if first is not None else None,
        first_visible_s=first,
        wall_s=time.monotonic() - start,
        input=timings["prompt_n"],
        tokens=timings["predicted_n"],
        decoded_s=timings["predicted_ms"] / 1000,
        tps=timings["predicted_per_second"],
    )
    print(json.dumps(result, indent=2))
    if first is None or finish != "stop":
        raise SystemExit("Incomplete reply. Exclude from quality comparisons.")


if __name__ == "__main__":
    main()
