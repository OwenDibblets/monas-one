"""Fake LM Studio-style engine for the memory end-to-end checks.
Logs every chat request (full messages) to /tmp/mem_calls.jsonl. The memory extractor (its system prompt starts with
'You maintain a small long-term memory') answers from /tmp/mem_extract.json, a list of {"if": keyword, "answer": text};
the first rule whose keyword is in the exchange wins. /tmp/mem_delay (seconds) slows the extractor down."""
import asyncio, json, os, sys, time
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

LOG = "/tmp/mem_calls.jsonl"
MODELS = [{"id": "fake-model", "type": "llm", "state": "loaded"}]


def sse(o): return b"data: " + json.dumps(o).encode() + b"\n\n"


async def models(request):
    return JSONResponse({"data": MODELS})


def rules():
    try:
        return json.load(open("/tmp/mem_extract.json"))
    except Exception:
        return []


async def chat(request):
    body = await request.json()
    msgs = body.get("messages", [])
    first = msgs[0]["content"] if msgs and isinstance(msgs[0].get("content"), str) else ""
    is_ex = first.startswith("You maintain a small long-term memory")
    with open(LOG, "a") as f:
        f.write(json.dumps({"extractor": is_ex, "stream": bool(body.get("stream")), "messages": msgs, "t": time.time()}) + "\n")
    if is_ex:
        if os.path.exists("/tmp/mem_delay"):
            await asyncio.sleep(float(open("/tmp/mem_delay").read() or 0))
        data = msgs[1]["content"]
        answer = '{"add":[],"forget":[]}'
        for r in rules():
            if r["if"].lower() in data.lower():
                answer = r["answer"]; break
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}})
    has_mem = msgs and msgs[0]["role"] == "system" and ("What you know about the user" in msgs[0]["content"] or "Earlier conversations" in msgs[0]["content"])
    reply = "Noted, here is a short answer." + (" (I used your memory.)" if has_mem else "")
    if not body.get("stream"):
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}})

    async def gen():
        yield sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        for w in reply.split(" "):
            yield sse({"choices": [{"index": 0, "delta": {"content": w + " "}, "finish_reason": None}]}); await asyncio.sleep(0.03)
        yield sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 9}})
        yield b"data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


app = Starlette(routes=[Route("/v1/models", models), Route("/api/v0/models", models), Route("/v1/chat/completions", chat, methods=["POST"])])
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
