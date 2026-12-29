#!/usr/bin/env python3
"""A player program for `benchmark/play.py --player NAME=command:...` that asks a language model behind an
OpenAI-compatible chat API: vLLM, SGLang, llama.cpp, or a hosted service.

Every turn it sends `system` as the system message and `input` as the one user message, as the models of matches 1 and
2 got them, and passes the model's visible reply on as it was written.  OpenAI's open-weight models take their rules
from another message, and vLLM's chat API does not move them there: ask gpt-oss with --system-as gpt-oss.  Mistral's
reasoning models think only when the system message ends with their makers' own words on how: --system-as mistral-reasoning
puts them there.  In the onboard RGB camera track the turn's picture goes with that message.  Sampling is the server's unless an option here
says otherwise.

  python benchmark/play.py --match qwen,rules --seeds 8 --out runs/qwen \
      --player "qwen=command:python examples/openai_player.py --base-url http://127.0.0.1:8000/v1 --model Qwen3.8-27B"

--base-url may name several servers of the same model, separated by commas: each program keeps to one of them, so
the games of a match spread over them.

A fault on the way (no connection, a timeout, HTTP 429 or 5xx) is not an answer: the call is made again.  A request the
service turns down (any other HTTP 4xx) is the brain's missing answer: the reply is empty and the turn counts as
invalid.  With --log DIR every call is written to DIR/calls-<pid>-<role>.jsonl: seconds, tokens, the reason the model
stopped, and the tries it took.  Standard library only.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request


SYSTEM_AS = {"system": ("system", "{}"), "developer": ("developer", "{}"),
             "gpt-oss": ("developer", "# Instructions\n\n{}\n\n"),             # as the model's own chat template writes it
             "mistral-reasoning": ("system", "{}")}
THINK = [                                                                # SYSTEM_PROMPT.txt of mistralai/Ministral-3-14B-Reasoning-2512 (Apache-2.0), which its model card asks to append
    {"type": "text", "text": "\n\n# HOW YOU SHOULD THINK AND ANSWER\n\nFirst draft your thinking process (inner monologue) until you arrive at a response. "
     "Format your response using Markdown, and use LaTeX for any mathematical equations. Write both your thoughts and the response in the same language as the input."
     "\n\nYour thinking process must follow the template below:"},
    {"type": "thinking", "thinking": "Your thoughts or/and draft, like working through an exercise on scratch paper. Be as casual and as long as you want until you are "
     "confident to generate the response to the user.", "closed": True},
    {"type": "text", "text": "Here, provide a self-contained response."}]


def ask(args, system, text, image):
    """One reply of the model: (visible text, what the service said about the call)."""
    content = text if image is None else [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
                                          {"type": "text", "text": text}]
    role, form = SYSTEM_AS[args.system_as]
    rules = form.format(system)
    if args.system_as == "mistral-reasoning":
        rules = [{"type": "text", "text": rules + THINK[0]["text"]}, *THINK[1:]]
    body = {"model": args.model, "max_tokens": args.max_tokens,
            "messages": [{"role": role, "content": rules}, {"role": "user", "content": content}]}
    for key in ("temperature", "top_p"):
        if getattr(args, key) is not None:
            body[key] = getattr(args, key)
    body.update(json.loads(args.extra_body))
    headers = {"Content-Type": "application/json"}
    if os.environ.get(args.api_key_env):
        headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"
    roots = [root.strip().rstrip("/") for root in args.base_url.split(",") if root.strip()]
    tries, began = 0, time.time()
    while True:
        tries += 1
        root = roots[(os.getpid() + tries - 1) % len(roots)]        # its own server; the next one after a fault
        request = urllib.request.Request(root + "/chat/completions", json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                answer = json.loads(response.read())
            message, choice = answer["choices"][0]["message"], answer["choices"][0]
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            return message.get("content") or "", {"tries": tries, "finish": choice.get("finish_reason"),
                                                  "usage": answer.get("usage"), "reasoning_chars": len(reasoning)}
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            if error.code != 429 and error.code < 500:              # turned down by the service: the missing answer
                return "", {"tries": tries, "refused": error.code, "detail": detail}
            fault = f"HTTP {error.code}: {detail}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError, IndexError) as error:
            fault = repr(error)
        if time.time() - began > args.give_up:
            raise SystemExit(f"openai_player: no answer from {args.base_url} after {tries} tries: {fault}")
        time.sleep(min(60.0, 2.0 * tries))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="the API's root, for example http://127.0.0.1:8000/v1; "
                        "several roots separated by commas spread the games over several servers")
    parser.add_argument("--model", required=True, help="the model's name at that service")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="the environment variable that holds the key")
    parser.add_argument("--max-tokens", type=int, default=16384, help="thinking and answer together")
    parser.add_argument("--system-as", choices=tuple(SYSTEM_AS), default="system", help="the message that carries the rules: the "
                        "system message; a developer message; gpt-oss's own form of one, headed '# Instructions'; or a system message that "
                        "ends with Mistral's words on how to think")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--extra-body", default="{}", help="JSON merged into every request, for example "
                        "'{\"chat_template_kwargs\": {\"enable_thinking\": false}}'")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds to wait for one reply")
    parser.add_argument("--give-up", type=float, default=7200.0, help="seconds of faults on the way before the program ends")
    parser.add_argument("--log", help="a folder for calls-<pid>-<role>.jsonl")
    args = parser.parse_args()
    log = None
    for line in sys.stdin:
        turn = json.loads(line)
        began = time.time()
        reply, call = ask(args, turn["system"], turn["input"], turn.get("image"))
        if args.log:
            if log is None:
                os.makedirs(args.log, exist_ok=True)
                log = open(os.path.join(args.log, f"calls-{os.getpid()}-{turn['role']}.jsonl"), "a", buffering=1)
            observation = turn["messages"][-1]["content"]
            log.write(json.dumps({"role": turn["role"], "observation_sha256": hashlib.sha256(observation.encode()).hexdigest(),
                                  "seconds": round(time.time() - began, 3), "reply_chars": len(reply), **call}) + "\n")
        tokens = (call.get("usage") or {}).get("completion_tokens")      # thinking and answer; a request that was turned down wrote none
        print(json.dumps({"reply": reply, **({"tokens": 0, "seconds": 0.0} if "refused" in call else {"tokens": tokens})}), flush=True)


if __name__ == "__main__":
    main()
