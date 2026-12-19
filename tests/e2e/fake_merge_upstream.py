"""Fake OpenAI-style vision engine for the batch merge checks (R:/L: side labels, overlapping screenshots).
Screenshot n is a PNG whose WIDTH is 300 + n. It shows conversation messages 5(n-1)+1 .. 5(n-1)+8, so consecutive
screenshots overlap by 3 messages. Message k is on the right when k % 3 != 0, else on the left; message 12 is
"Yeah it's amazing claire" (left). Every 7th screenshot's last bubble is cut. Message 1 follows a date separator and so
does message 41. Screenshots numbered in /tmp/merge2_fail (one per line) answer 500. Plain chat requests are echoed.
  python fake_merge_upstream.py PORT"""
import asyncio, base64, io, json, os, sys, time
from PIL import Image
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

MODELS = [{"id": "seer-9b", "type": "vlm", "state": "loaded"}, {"id": "fake-model", "type": "llm", "state": "loaded"}]
LOG = "/tmp/merge2_calls.jsonl"
FAIL = "/tmp/merge2_fail"


def sse(o): return b"data: " + json.dumps(o).encode() + b"\n\n"


async def models(request):
    return JSONResponse({"data": MODELS})


def shot_no(url):
    raw = base64.b64decode(url.split(",", 1)[1])
    w = Image.open(io.BytesIO(raw)).width
    return (round(w / 1.5) if w > 400 else w) - 300       # the hub's last retry re-encodes the picture 1.5x larger


def msg(k):
    if k == 12:
        return "Yeah it's amazing claire"
    return f"message number {k} about the weekend plans and a bit more text {k * 13}"


def lines_for(n):
    first = 5 * (n - 1) + 1
    out = []
    for k in range(first, first + 8):
        if k in (1, 41):
            out.append("--- Tue, Dec 9, 11:47 PM ---" if k == 1 else "--- Wed, Dec 10, 9:02 AM ---")
        text = msg(k)
        if n % 7 == 0 and k == first + 7:
            text = text[:30] + " [cut]"
        if n % 7 == 1 and n > 1 and k == first:
            text = msg(k)           # the next screenshot shows it complete
        out.append(f"{'L' if k % 3 == 0 else 'R'}: {text}")
    return out


async def chat(request):
    body = await request.json()
    msgs = body.get("messages", [])
    last = msgs[-1]
    parts = last["content"] if isinstance(last.get("content"), list) else []
    imgs = [p for p in parts if p.get("type") == "image_url"]
    with open(LOG, "a") as f:
        f.write(json.dumps({"images": len(imgs), "roles": [m["role"] for m in msgs], "temperature": body.get("temperature"), "t": time.time()}) + "\n")
    if imgs:
        await asyncio.sleep(0.03)
        nums = [shot_no(u["image_url"]["url"]) for u in imgs]
        failing = set(int(x) for x in open(FAIL).read().split()) if os.path.exists(FAIL) else set()
        if any(n in failing for n in nums):
            return JSONResponse({"error": {"message": "boom"}}, status_code=500)
        out = []
        for n in nums:
            if len(nums) > 1:
                out.append(f"=== image {n} ===")
            out += lines_for(n)
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "\n".join(out)}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}})
    has_doc = any(m["role"] == "system" and "<document>" in str(m["content"]) for m in msgs)
    reply = f"Echo roles={','.join(m['role'] for m in msgs)} doc={'yes' if has_doc else 'no'}"
    if has_doc:
        d = next(m["content"] for m in msgs if m["role"] == "system" and "<document>" in str(m["content"]))
        reply += " first=" + d.split("<document>\n", 1)[1].split("\n", 1)[0]
        open("/tmp/merge2_pinned.txt", "w").write(d)
    if not body.get("stream"):
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}})

    async def gen():
        yield sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        for w in reply.split(" "):
            yield sse({"choices": [{"index": 0, "delta": {"content": w + " "}, "finish_reason": None}]}); await asyncio.sleep(0.02)
        yield sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": len(reply.split())}})
        yield b"data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


app = Starlette(routes=[Route("/v1/models", models), Route("/api/v0/models", models), Route("/v1/chat/completions", chat, methods=["POST"])])
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning", access_log=False)
