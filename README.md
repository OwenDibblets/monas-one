# monas one

One hub and one app for all your AI computers. Apache-2.0. It never loads a model; engines (qengine, Strata, LM Studio, cloud APIs) do that.

- **Hub**: runs on the always-on computer. It keeps the list of computers, the model names apps use, channels (with local-only rules), and the access token. Apps talk to one OpenAI-compatible address.
- **App**: the same web app everywhere. On the hub computer and on other Macs it is a native window (`monas one.app`). On iPhone it is a home-screen app.

## Install on the hub computer (for example a MacBook Air)

1. Unzip `monas-one-app.zip`, move `monas one.app` to Applications, and open it (first time: right-click, Open).
   If macOS says it is damaged, run in Terminal: `xattr -dr com.apple.quarantine "/Applications/monas one.app"`
2. When asked, press **Run the hub here**. The hub then starts at every login and keeps running when the window is closed.
3. Share it over Tailscale (nothing is public): `tailscale serve --bg 1250`. Tailscale prints the address, such as `https://air.your-tailnet.ts.net`.

## Install on another Mac (second machine)

Same zip. When asked, press **Connect to my hub** and paste the address from step 3. To switch later, delete `~/Library/Application Support/monas/mode` and open the app again.

## iPhone

Install Tailscale and sign in, open the hub address in Safari, then Share > Add to Home Screen. It opens full screen with the monas icon.

## Updating

The zip install is a one-time step; this version is the last zip you need. After that, updates install into the hub's private environment, so every device (Mac window, other Macs, iPhone) gets them at once.

1. Updates always come from `OwenDibblets/monas-one`; the source cannot be changed from the app or API.
2. Build: `bash packaging/build_app.sh`. It writes `dist/monas_one-<version>-py3-none-any.whl` and `dist/SHA256SUMS`.
3. On GitHub, create a release with a higher version and attach both files.
4. In Settings, press Check, then Update. The wheel is only downloaded from github.com, its SHA-256 is verified, and it is installed with pip (no dependencies). Nothing updates by itself.

The previous wheel is kept so you can roll back. The hub restarts after an update; the login service restarts it automatically (the no-launchd fallback in the launcher also loops).

## Run from the command line

```
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[app]"
python -m monas serve            # hub, no window (port 1250)
python -m monas client --url https://air.your-tailnet.ts.net
```

Logs: `~/Library/Logs/monas.log`. Data: `~/.monas`. Stop the hub: `launchctl bootout gui/$(id -u)/dev.monas.hub`.

## Memory notes (0.6.0)

Under Channels, turn on Memory for a channel to give its models notes from your Mindcorpus before they answer. Set the lookup command with `PUT /api/hub/memory` (for example `["ssh","you@m5-pro","search-cmd"]`; no shell is used) and check it with `GET /api/hub/memory/test`. Memory channels are always local-only, and notes are never saved to tasks or logs. See API.md.
