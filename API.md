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
- `PUT/DELETE /api/hub/channels/{name}` `{local_only, model?, memory?}`. `memory: true` also forces `local_only`; a field left out (`local_only`, `model`, `memory`) keeps its current value.
- Memory lookup (token-guarded; with no token set, only the window on the hub computer): `GET/PUT /api/hub/memory` `{command: ["ssh","user@host","search-cmd"], timeout?: 8, max_snippets?: 5, max_chars?: 2000}` (the last two must be whole numbers). The command's output is cut off at 64 KB (the command is then killed with anything it started). The command is a non-empty list of strings and is never run through a shell. `GET /api/hub/memory/test` runs it with the query `test` and returns `{ok, count, ms, error?}` (never the notes).
- Browsers: a request to `/api` or `/v1` from another site (`Sec-Fetch-Site` cross-site or same-site, or an `Origin` that is not the hub's own address) is refused with `403` unless it carries a valid bearer token. `/docs`, `/redoc` and `/openapi.json` are off.
- `POST /api/hub/token/rotate` (token shown once; only its hash is stored), `DELETE /api/hub/token`
- `POST /api/hub/resolve` `{model, channel?}` shows where a request would go.


## Memory channels

On a channel with `memory: true` the hub runs the memory command before the model answers (chat and tasks). The command gets `{"query": "<last user message, max 500 chars>"}` on stdin and prints `{"snippets":[{"text","source"}]}` or plain text lines. The notes are added as a system message at the front for that request only; they are never stored in `tasks.json` or logs, and the query is never logged. These requests are always local-only. The reply header `X-Monas-Memory` is `used`, `none` (nothing found) or `unavailable` (command failed, missing, timed out, or returned bad JSON); the request continues without notes in the last two cases.

## Updates

`GET /api/update` shows the current version; the source is pinned to `OwenDibblets/monas-one`. `PUT /api/update` is accepted for older clients but ignores any `repo`. `POST /api/update/check`, `/apply` and `/rollback` need the token (or the window on the hub computer). A wheel whose filename version is not higher than the installed one is refused. If two starts in a row never answer `/api/status` within 60 seconds after an update, the hub reinstalls the previous wheel on the next start.

## Models found automatically

`GET /v1/models` lists your own model names first, then every model a linked computer reports by itself.
A request for a model that no route names is sent to a computer that reported it, with the same name.
Local-only rules and failover apply the same way. A computer that goes offline keeps its last known models listed.

## Tasks

A task is a prompt the hub runs once in the background. It then waits for review.

- `GET /api/tasks`, `GET /api/tasks/{id}`
- `POST /api/tasks` `{prompt, channel?, model?, local_only?}`
- `POST /api/tasks/{id}/reply` `{content}` (re-runs the thread; 409 while running)
- `PATCH /api/tasks/{id}` `{status: "ready" | "done"}`
- `DELETE /api/tasks/{id}`

Status: `running`, `ready`, `done`, `failed`. Tasks in a local-only channel never reach a cloud device.
