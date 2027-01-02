# monas one API

One address, `http://<hub>:1250`. With a token set, `/v1` and `/api` need `Authorization: Bearer <token>`; `/health`, `/` and `/ui/*` stay open. This computer's own window is exempt only for direct loopback requests, and only when the `Host` header is `localhost`, `127.0.0.1`, `[::1]` or this computer's hostname (DNS-rebinding defence); a request that carries the valid token is not held to that rule.

## OpenAI-compatible
- `GET /v1/models`: the model names set up under Computers.
- `POST /v1/chat/completions`: the hub picks the computer, sends the request (renaming the model if the route says so), and returns the reply. Tool calls the engine returned as raw `<tool_call>` text come back as structured `tool_calls`. Streaming works; requests with tools are buffered so calls can be parsed.
- Channel: header `X-Monas-Channel` or body `channel` (removed before forwarding). A channel may have a default `model`, used when a request names no model or asks for `default`.
- Local only: header `X-Monas-Local-Only` (any value except empty, `0`, `false`, `no`, `off` locks) or body `local_only` (same rule for text values), or a local-only channel. Refused with `403` rather than sent to a computer flagged `cloud`. Channel names match without regard to case or surrounding spaces. Computers at well-known cloud APIs (api.openai.com, api.anthropic.com, openrouter.ai, generativelanguage.googleapis.com, api.groq.com, api.together.xyz, api.mistral.ai, api.deepseek.com) are always treated as `cloud`, whatever the stored flag.
- A `channel` that is not text (list, object, number) is a `400`.
- A request that names a channel that does not exist still works and is not local-only; the reply carries `X-Monas-Channel-Known: false`.
- If the chosen computer cannot be connected to, the hub drops its cached probe and tries the next route once (never a cloud route on a local-only request). Streams retry only before any byte arrives.
- Errors: `404` no model name matches, `403` local-only blocked, `503` every computer for that name is offline, `502` the engine failed.

## Management
- `GET /api/status`, `GET /api/metrics`, `GET /api/logs?since=`
- `GET/POST /api/devices`, `PATCH/DELETE /api/devices/{id}` (changes need the token, or the window on the hub computer). A device is `{name, url, kind: qengine|lmstudio|openai, cloud?, always_on?, token?}`. Tokens are stored `0600` and never returned.
- `GET /api/hub`; `PUT /api/hub/routes` `{name, device, match?, upstream_model?, position?}`; `DELETE /api/hub/routes/{name}?device=`. The same name on two computers is a fallback chain: the first one online answers. `match` is a glob such as `qwen4*`.
- `PUT/DELETE /api/hub/channels/{name}` `{local_only, model?}`; a field left out keeps its current value. A `memory` field from an older client is ignored.
- Browsers: a request to `/api` or `/v1` from another site (`Sec-Fetch-Site` cross-site or same-site, or an `Origin` that is not the hub's own address) is refused with `403` unless it carries a valid bearer token. `/docs`, `/redoc` and `/openapi.json` are off.
- `POST /api/hub/token/rotate` (token shown once; only its hash is stored), `DELETE /api/hub/token`
- `POST /api/hub/resolve` `{model, channel?}` shows where a request would go.


## Built-in memory (0.7.6)

Always on; there is no switch. The hub keeps short facts about the user (`<data>/memory/`, owner-only, append-only log that is compacted) and adds the relevant ones to a request as ONE system message at the very front. Memory text is only given to computers that are not `cloud`: on a cloud route the hub skips it (no reroute, no failure). If a request fails over to a cloud computer, the memory message is removed first.

Reply headers: `X-Monas-Memory` is `used`, `none`, `unavailable` or `skipped-cloud`; `X-Monas-Memory-Count`, `X-Monas-Memory-Ids` (up to 20 ids), `X-Monas-Memory-Chats` (past-chat snippets used). Request header `X-Monas-Memory-Exclude: id,id` (up to 50) leaves facts out of that request. Older hubs have `memory` keys in `hub.json` dropped on load.

Chat commands, answered by the hub without a model call: `remember that ...`, `forget ...`, `forget everything` (only points to Settings; use the forget-all route to wipe). `forget ...` deletes a single clear match, otherwise it asks you to choose in Settings.

All `/api/memory*` routes need the token (with no token set, only the window on the hub computer; otherwise `403`).
- `GET /api/memory?q=&kind=&offset=&limit=&history=&ids=&recent=` list; `POST /api/memory` `{text, kind?, topic?, pinned?, rewrite?}` add (`409` at 2000 live facts; secrets and card/SSN-like text are refused with `422`).
- `PATCH/DELETE /api/memory/{id}`. Delete erases the text from disk.
- `GET /api/memory/stats`, `GET/PUT /api/memory/settings` `{auto_save: off|ask|on (default ask), memory_model, max_recall (1-20, default 8), use_past_chats (default true), embed_device, embed_model}`.
- `POST /api/memory/recall` `{query}` shows which ids would be used (debug).
- `GET /api/memory/pending`, `POST /api/memory/pending/{id}/keep|dismiss`. Proposals expire after 14 days. Forget suggestions are only ever proposals.
- `GET /api/memory/export?format=json|markdown&download=1`, `POST /api/memory/import`.
- `POST /api/memory/forget-all` `{confirm: "forget everything"}`.
- `POST /api/memory/seed` re-imports the starter memory (deduplicated, source `seed`). The starter set (`monas/seed_memory.json`, shipped empty) loads once on the first start with an empty store (marker `seed.done`) and never again, even after Forget everything. Test-only env `MONAS_SEED=0` skips it.
- Past chats: `GET /api/chat/search?q=&channel=&limit=` returns `{message_id, channel, role, ts, snippet, score}` (normal `/api` auth). `GET /api/memory/mine` status; `POST /api/memory/mine` `{channels?, since?}` starts "Learn from past chats" (local model only, resumable, pauses while a reply streams, at most 200 facts per run); `POST /api/memory/mine/cancel`.
- Live updates: SSE `event: memory` `{what: facts|pending|settings|mine, n}`; never carries text.

Saving: after a reply the hub itself answered in chat (`X-Monas-Thread`/`X-Monas-Msg`), a local model proposes up to 5 facts (Ask), saves them (On, with Undo for 10 minutes) or does nothing (Off). Plain API clients do not trigger it.

## Updates

`GET /api/update` shows the current version; the source is pinned to `OwenDibblets/monas-one`. `PUT /api/update` is accepted for older clients but ignores any `repo`. `POST /api/update/check`, `/apply` and `/rollback` need the token (or the window on the hub computer). A wheel whose filename version is not higher than the installed one is refused. If two starts in a row never answer `/api/status` within 60 seconds after an update, the hub reinstalls the previous wheel on the next start.

## Models found automatically

`GET /v1/models` lists your own model names first, then every model a linked computer reports by itself.
A request for a model that no route names is sent to a computer that reported it, with the same name.
Local-only rules and failover apply the same way. A computer that goes offline keeps its last known models listed.

## Tasks

A task is a prompt the hub runs once in the background. It then waits for review.

- A task that names no model goes to the loaded model on your own computers that suits it (code, long work, agent or a quick question), and its activity says which.
- `GET/POST /api/projects` `{name}`, `PATCH /api/projects/{id}` `{name?, instructions?, files?}`, `POST .../chats` `{chat, add}`, `DELETE`. The app puts a project's instructions and files in front of the model.
- `GET/POST /api/schedules` `{prompt, time: "HH:MM", days?: [0-6, Monday first], agent?}`, `PATCH /api/schedules/{id}` `{enabled}`, `POST .../run`, `DELETE`. Each due run is an ordinary task on your own computers, by the hub's clock.
- `GET /api/tasks`, `GET /api/tasks/{id}`
- `POST /api/tasks` `{prompt, channel?, model?, local_only?}`
- `POST /api/tasks/{id}/reply` `{content}` (re-runs the thread; 409 while running)
- `PATCH /api/tasks/{id}` `{status: "ready" | "done"}`
- `DELETE /api/tasks/{id}`

Status: `proposed`, `approved`, `running`, `ready`, `done`, `declined`, `dismissed`, `failed`. Tasks in a local-only channel never reach a cloud device.

Approval. A task made by a person with `POST /api/tasks` runs at once, as before. A task made with `{propose: true, source?}` is only `proposed`; so is one a model suggests in a hub-owned reply with a fenced block whose info string is exactly `task` (at most 3 per reply, 8000 characters each). A model can only propose; nothing in a reply can approve or start a task.

- `POST /api/tasks/{id}/approve` (proposed -> approved), `/decline` (proposed -> declined), `/start` (approved -> running), `/dismiss` (approved -> dismissed). Each returns the task. Repeating a move that already happened is 200 and changes nothing; any other illegal move is 409. `reply` and `PATCH` on a proposal state are 409.
- Every change sends an `event: tasks` (no id) on `/api/chat/events`; clients refetch `GET /api/tasks`.

## Chat sync

The hub keeps every chat (`<data>/chat/<channel>.jsonl`, owner-only) so all devices show the same thing. Same auth as the rest of `/api`. Channel `""` is stored and addressed as `_all`. Ids are made by the client (8-64 of `A-Za-z0-9_-`, normally a ULID). `seq` orders a channel; `rev` is one counter for the whole hub.

- `GET /api/chat/changes?since=N&limit=500` -> `{rev, more, msgs:[{channel,...}], prefs}`. `since=0` gives the last 200 per channel. When `more` is true, continue from the returned `rev`.
- `GET /api/chat/{ch}/messages?before_seq=&limit=200` -> `{channel, more, msgs}` (oldest first, no deleted).
- `PUT /api/chat/{ch}/messages/{id}` creates (201) or repeats (200) -> `{rev, msg}`. An existing message keeps its content; only `seen` (false to true), `react`, `tps` and `deleted` (true) can change.
- `PATCH` the same path with `react`, `seen`, `tps` or `deleted` -> 200, 404 or 400.
- `POST /api/chat/{ch}/clear` -> `{rev, cleared}`. `POST /api/chat/import` `{device, threads:{ch:[{role,content,...}]}}` -> `{imported, skipped, rev}`.
- `GET /api/prefs`, `PUT /api/prefs` `{model?, local?, think?, favs?}` (other keys: 400). `favs` is a JSON list of favorite model ids (at most 64, 160 characters each, 5 KB; anything else 400/413); the hub stores it as canonical JSON text. A request with no model, `""`, `"default"` or `"auto"` lets the hub choose: a favorite on an online computer, else a model loaded on one, else any model on an online computer (local-only rules and failover apply); 503 only if no computer is online, naming the offline ones -> `{rev, values:{key:{v,rev}}}`.
- `GET /api/chat/events?since=N` is a server-sent stream: `event: msg` (with `id: <rev>`), `event: delta` `{id,k,at,s}` (no id), `event: prefs`, and `: hb` every 15 s.
- Limits: content and reasoning 256 KB each, body 1 MB, 5000 messages per channel, prefs 8 KB (413).

Hub-owned replies: send `X-Monas-Thread: <channel>` and `X-Monas-Msg: <assistant message id>` with a streaming `/v1/chat/completions` request. The hub writes the reply into the store as it arrives, even if you disconnect. Without both headers nothing changes. Optional: `X-Monas-After: <user message id>` names the question being answered; if that message reaches the hub after the reply started, it is placed before the reply. `X-Monas-Thread-Enc: 1` says the thread value is percent-encoded (needed for names with non-ASCII characters).

### Pictures

- `PUT /api/chat/blob` with the raw image bytes as the body -> `{id, size, type}`. `id` is the SHA-256 of the bytes (64 lowercase hex). The hub decides the type from the first bytes (JPEG, PNG, WebP, GIF only) and ignores the client's `Content-Type`; anything else is 415, over 8 MB is 413. The same bytes are stored once, in `<data>/chat/blobs/<id>.<ext>` (owner-only).
- `GET /api/chat/blob/{id}` -> the bytes, with the sniffed type, `X-Content-Type-Options: nosniff` and `Content-Security-Policy: default-src 'none'`. A bad or unknown id is 404. A browser `<img>` cannot send the token, so fetch it and use an object URL.
- A user message can carry `images: [id, ...]` (at most 4, each already uploaded, else 400). Like `content`, it cannot change after the message exists. Messages always have the field (`[]` when empty). Upload the blobs before the message.
- Pictures are sent to the model in `/v1/chat/completions` as OpenAI content parts: `content: [{type:"text",text}, {type:"image_url",image_url:{url:"data:image/jpeg;base64,..."}}]`. This route accepts bodies up to 24 MB (every other route keeps its limit). If the engine answers 400/422 and mentions images or vision, the hub replies `400 {error:{type:"no_vision", message:"This model can't read images. Pick a vision model."}}`; on a streamed (hub-owned) reply the message is marked failed with that text and the stream carries a `monas_error` field.
- `DELETE /api/chat/blob/{id}` -> `{ok, deleted: 1}`; 404 when unknown; 409 when a chat message still uses it (an active import job's pictures are kept by the job itself).

- `GET /api/devices` lists a `vision` object per computer, `{model: true|false}`, where the engine says (LM Studio `type: "vlm"`).

### Pinned context

One document per channel can be pinned. The client puts it at the front of the request as a `system` message; the hub never edits a request.

- `PUT /api/chat/{ch}/context` `{doc, title}` (`doc` is an import job id; title at most 120 characters) -> `{context, rev}`. `GET` returns `{context}` (`null` when nothing is pinned). `DELETE` unpins (404 when nothing is).
- `/api/chat/changes` carries `ctx`, and the event stream carries `event: ctx` `{channel, ctx:{doc,title,rev}}` (`doc: null` when removed), with `id: <rev>`.

### Stop

- `POST /api/chat/{ch}/messages/{id}/stop` -> `{stopped: bool}`. Ends a hub-owned reply that is running; what arrived is kept and the message is `done`, not failed.

## Screenshot import (batch)

Reads many screenshots with a vision model, one per request by default, and keeps one text transcript. Same auth as `/api`. One job runs at a time on the hub; the rest wait. Jobs survive a restart (`<data>/batch/`, owner-only) and carry on. The memory hook is never added. A 404 on these routes means an older hub.

- `POST /api/batch/jobs` `{images:[blob id,...] (1-300), preset?: "messages"|"documents"|"plain", model?: "" (auto: a vision model), chunk?: 1-10 (1), me_name?, them_name? (40), channel?, delete_images?: true, local_only?: true}` -> `{id}`. Upload the pictures first with `PUT /api/chat/blob`. No vision model found is 404 (403 if local-only blocks it, 503 if no computer is online).
- `GET /api/batch/jobs` and `GET /api/batch/jobs/{id}` -> `{id, status: queued|running|done|failed|cancelled, preset, images, chunk, total_chunks, done_chunks, errors, read, unread: [screenshot numbers], items, fmt, title, model, model_used, words, ...}`. No image ids and no transcript text in these. `read` is how many screenshots were read, `unread` lists the numbers that were not, `items` is the number of things to check (set when the job ends). `fmt` is 2 for a text-message job made by 0.7.4 or later (merged transcript) and null otherwise. Each `errors` entry is `{chunk, from, to, error, reason?}`; for a text-message job `from == to` is one screenshot and `reason` is `timeout`, `blank`, `refused`, `loop`, `decode error` or `other` (`note` marks a warning, not a failure).
- `POST /api/batch/jobs/{id}/cancel`; `DELETE /api/batch/jobs/{id}` (409 while queued or running; also unpins it).
- `GET /api/batch/docs/{id}?format=txt|context|jsonl|report` (default `txt`). All are served as text with `nosniff` and CSP `default-src 'none'`; `?download=1` adds `Content-Disposition: attachment` (`transcript-<id>.txt`, `transcript-<id>.jsonl`, `report-<id>.txt`). An unknown format is 400.
  - `txt`: what people read. A manifest line (`116 screenshots · 114 read · 2 unread (7, 20) · 3 items to check`), then `Alex: ...` / `Jordan: ...` lines, `--- date ---` separators, `[GAP: screenshot 7 not read]` for an unread screenshot, reactions as indented `[reaction: x]` lines, and ` ⚑` after a message that needs a look (` [cut]` too when a message was never completed).
  - `context`: the clean text that is pinned to a chat and counted for tokens: the manifest line without the item count, a `(N items flagged)` line, and the messages with no flag marks.
  - `jsonl`: one JSON object per line and per message, separator or gap: `{seq, sources: [screenshot numbers], speaker, speaker_confidence (0-1), speaker_method: "alignment", side: "left"|"right"|null, text, image_placeholder, reactions: [...], flags: [...], kind: "message"|"separator"|"gap"}`. Flags: `no-overlap`, `partial-overlap`, `possible-duplicate`, `truncated`, `check-speaker`, `side-conflict`, `joined-line`, `gap`.
  - `report`: the coverage manifest (read, unread with a reason each) and the discrepancy log, as plain text.
  - `jsonl` and `report` are 404 for a job that has no merged data (documents, plain text, and every job made by 0.7.3 or earlier). `txt` and `context` still work for those and return their stored text.
- Text messages (preset `messages`): the model reads each screenshot on its own and labels each bubble only by its SIDE (`R:` right = the phone's owner, `L:` left); it is never shown earlier transcript text and never asked for names. The hub keeps these readings in `<data>/batch/<id>.raw.jsonl` (owner-only, one line per screenshot) and renders the transcript from them with a pure function: a bubble on the right is `me_name` (default `Me`), on the left `them_name` (default `Them`). Overlapping screenshots are merged by fuzzy matching of the end of the transcript so far with the start of the next screenshot; each message lists the screenshots it came from. Nothing is re-ordered, and nothing is dropped except what a detected overlap explains. With `chunk` > 1 the model must write `=== image N ===` before each screenshot; if it does not, those screenshots are read one by one.
- Each screenshot is tried up to three times (as usual; then plainer with temperature 0.3 and a repetition penalty; then re-encoded as JPEG at 1568 px, or enlarged 1.5x when smaller, with a one-line prompt), each request waits at most 300 s. A screenshot that still fails leaves one `[GAP: screenshot N not read]` line and an entry in `errors`/`unread`. After 5 screenshots in a row fail, the job stops as `failed` (what was read is kept). `documents` and `plain` still try each chunk twice and leave `[chunk N: could not read screenshots X-Y]`.
- A job that was queued or running under 0.7.3 or earlier cannot continue (it has no raw readings) and becomes `failed` ("Started by an older version"). Finished older jobs stay viewable as text only and cannot be merged again.
- With `delete_images`, the screenshots are deleted from the hub when the job ends, unless a chat message or another job uses them, or some screenshot could not be read.
- `event: batch` on the event stream (no id) tells clients to refetch the job list.


## Push notifications (Web Push)

The hub sends standard Web Push (VAPID, RFC 8292; payload encryption RFC 8291 `aes128gcm`) straight to the phone's push service (Apple, Google, Mozilla or Microsoft). No other service or app. iOS 16.4+ delivers it only to a web app added to the Home Screen, over HTTPS (for example `tailscale serve`). It needs the `cryptography` package; without it the hub still runs and `GET /api/push/key` says `supported: false` with the reason. Same auth, CSRF and Host rules as the rest of `/api`.

- `GET /api/push/key` -> `{public_key (base64url, 65 bytes), supported, reason}`. The signing key is made on first use in `<data>/push/vapid.pem` (owner-only) and is never returned or logged.
- `POST /api/push/subscribe` `{subscription: {endpoint, keys: {p256dh, auth}}, device_label?, prefs?: {replies, tasks, imports, preview}}` -> the device `{id, label, prefs, created, last_ok, last_error, host}`. Repeating it for the same endpoint updates it and keeps its prefs. The endpoint must be https on a known push service (`web.push.apple.com`, `push.apple.com`, `fcm.googleapis.com`, `updates.push.services.mozilla.com`, `*.notify.windows.com`), else 400. At most 20 devices (409). Bodies over 16 KB are 413. Defaults: replies, tasks and imports on, `preview` off.
- `PATCH /api/push/subscribe` `{endpoint, prefs?, device_label?}`; `DELETE /api/push/subscribe` `{endpoint}` -> `{ok, removed}`.
- `POST /api/push/status` `{endpoint}` -> `{subscribed, device, current_key}` (`current_key` is false when the hub's key changed and the device must subscribe again).
- `GET /api/push/subscriptions` -> `{subscriptions: [{id, label, prefs, created, last_ok, last_error, host}], max}`. Never the endpoint or keys.
- `POST /api/push/test` `{endpoint}` -> `{ok, status, reason, removed?}`; sends a test notification to that device (one every 3 seconds).
- `GET/PUT /api/push/settings` `{subject}`: the contact sent with each push (`sub` claim; `mailto:` or `https://`; default `mailto:monas@example.com`; empty resets it). Apple wants a valid one.
- `POST /api/presence` `{cid, visible, channel?, sub?}`: the app calls it when it becomes visible or hidden and every 30 s while visible. `sub` is the device id from the status call. A visible report counts for 60 s.
- `POST /api/push/install`: installs the `cryptography` package (fixed command) and restarts the hub. Same permission as an update (token, or the window on the hub computer). Updates install with `--no-deps`, so an older install may need this once.

When a device is notified (never for your own messages):

- A hub-written reply finishes (not stopped, not failed): only if that device is not watching the channel (visible in the last 60 s on that channel, with the event stream connected), and either the reply took at least 8 s or the device reported it went to the background. A phone that is looking at the app is not pushed; a Mac that is looking does not silence the phone.
- A task becomes `proposed` and waits for approval. A batch import ends `done` or `failed` (not `cancelled`).
- At most one per kind and channel per 20 s. TTL 3600, urgency normal, `Topic` per kind so a newer one replaces an older one still waiting.
- A `404` or `410` from the push service removes the device.

Payload (encrypted): `{kind, title, body, channel, tag, url}`. The text is generic: `monas · reply ready`, `monas · task needs approval`, `monas · import finished: 114 of 116 read`. With `preview` on, a reply's `body` is its first 100 characters, but never for a channel that is local only, when memory was used, or when the request asked for local only.

Also new: `GET /sw.js` (the service worker; root scope, `Cache-Control: no-cache`, `Service-Worker-Allowed: /`) and a full web app manifest at `/ui/brand/manifest.webmanifest`. The environment variable `MONAS_PUSH_TEST_HOSTS` (`host:port`, comma separated, read once at start) lets tests use a fake push service over http; it is not for production.
