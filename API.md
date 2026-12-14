# monas one API

One address, `http://<hub>:1250`. With a token set, `/v1` and `/api` need `Authorization: Bearer <token>`; `/health`, `/` and `/ui/*` stay open. This computer's own window is exempt only for direct loopback requests.

## OpenAI-compatible
- `GET /v1/models`: the model names set up under Computers.
- `POST /v1/chat/completions`: the hub picks the computer, sends the request (renaming the model if the route says so), and returns the reply. Tool calls the engine returned as raw `<tool_call>` text come back as structured `tool_calls`. Streaming works; requests with tools are buffered so calls can be parsed.
- Channel: header `X-Monas-Channel` or body `channel` (removed before forwarding). A channel may have a default `model`, used when a request names no model or asks for `default`.
- Local only: header `X-Monas-Local-Only: true` or body `local_only: true`, or a local-only channel. Refused with `403` rather than sent to a computer flagged `cloud`.
- Errors: `404` no model name matches, `403` local-only blocked, `503` every computer for that name is offline, `502` the engine failed.

## Management
- `GET /api/status`, `GET /api/metrics`, `GET /api/logs?since=`
- `GET/POST /api/devices`, `PATCH/DELETE /api/devices/{id}`. A device is `{name, url, kind: qengine|lmstudio|openai, cloud?, always_on?, token?}`. Tokens are stored `0600` and never returned.
- `GET /api/hub`; `PUT /api/hub/routes` `{name, device, match?, upstream_model?, position?}`; `DELETE /api/hub/routes/{name}?device=`. The same name on two computers is a fallback chain: the first one online answers. `match` is a glob such as `qwen4*`.
- `PUT/DELETE /api/hub/channels/{name}` `{local_only, model?}`
- `POST /api/hub/token/rotate` (token shown once; only its hash is stored), `DELETE /api/hub/token`
- `POST /api/hub/resolve` `{model, channel?}` shows where a request would go.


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
