#!/bin/bash
# monas one launcher. Lives at "monas one.app/Contents/MacOS/monas".
# First launch asks one question: is this the always-on computer that runs the hub, or a computer that connects to it?
#   hub computer  -> a background hub (starts at login) plus a window on it
#   other computer -> only a window on your hub's address

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$APP_DIR/Resources/monas-one"
SUPPORT="$HOME/Library/Application Support/monas"
VENV="$SUPPORT/venv"
BUILD="$SUPPORT/build-src"
LOG="$HOME/Library/Logs/monas.log"
VERSION="$(cat "$APP_DIR/Resources/VERSION" 2>/dev/null || echo 0)"
PORT="${MONAS_PORT:-1250}"
PLIST="$HOME/Library/LaunchAgents/dev.monas.hub.plist"
LABEL="dev.monas.hub"
PIPOPTS="--disable-pip-version-check --retries 10 --timeout 60"

mkdir -p "$SUPPORT" "$(dirname "$LOG")" "$HOME/Library/LaunchAgents"
exec >>"$LOG" 2>&1

say() { osascript -e "display notification \"$1\" with title \"monas one\"" >/dev/null 2>&1 || true; }
fail() {
  echo "ERROR: $1"
  osascript -e "display dialog \"$1\" buttons {\"OK\"} default button \"OK\" with title \"monas one\" with icon caution" >/dev/null 2>&1 || true
  exit 1
}
ask_button() {  # ask_button "question" "left button" "right button" -> prints the pressed button
  osascript -e "button returned of (display dialog \"$1\" buttons {\"$2\", \"$3\"} default button \"$3\" with title \"monas one\")" 2>/dev/null
}

echo "--- $(date) launch (version $VERSION)"

# Find a Python 3.10 or newer.
PY=""
for p in /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
         /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3 "$(command -v python3 2>/dev/null)"; do
  [ -n "$p" ] && [ -x "$p" ] && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null && PY="$p" && break
done
if [ -z "$PY" ] && [ ! -x "$VENV/bin/python" ]; then
  open "https://www.python.org/downloads/macos/" >/dev/null 2>&1
  fail "monas one needs Python 3.10 or newer. A download page was opened. Install it, then open monas one again."
fi

# First launch, or the app was updated: install the small core (no model software, so this is quick).
if [ ! -x "$VENV/bin/python" ] || [ "$(cat "$SUPPORT/installed-version" 2>/dev/null)" != "$VERSION" ]; then
  say "Setting up monas one. This takes about a minute the first time."
  launchctl bootout "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true
  rm -rf "$VENV"
  "$PY" -m venv "$VENV" || fail "Could not create the Python environment. Details are in ~/Library/Logs/monas.log"
  rm -rf "$BUILD" && cp -R "$SRC" "$BUILD" && chmod -R u+w "$BUILD" || fail "Could not prepare the install files. Details are in ~/Library/Logs/monas.log"
  "$VENV/bin/python" -m pip install $PIPOPTS --upgrade pip || fail "Setup could not download its files. Check your internet connection, then open monas one again."
  "$VENV/bin/python" -m pip install $PIPOPTS "$BUILD[app]" || fail "Setup could not install monas one. The reason is at the end of ~/Library/Logs/monas.log"
  rm -rf "$BUILD"
  echo "$VERSION" > "$SUPPORT/installed-version"
fi

# Which kind of computer is this? Asked once; delete the "mode" file in the support folder to be asked again.
MODE="$(cat "$SUPPORT/mode" 2>/dev/null)"
if [ "$MODE" != "hub" ] && [ "$MODE" != "client" ]; then
  ANSWER="$(ask_button "Is this the always-on computer that runs your monas hub (usually your M2 Air), or a computer that connects to it?" "Connect to my hub" "Run the hub here")"
  case "$ANSWER" in
    "Run the hub here") MODE=hub ;;
    "Connect to my hub") MODE=client ;;
    *) exit 0 ;;
  esac
  echo "$MODE" > "$SUPPORT/mode"
fi

if [ "$MODE" = "client" ]; then
  URL="$(cat "$SUPPORT/hub-url" 2>/dev/null)"
  if [ -z "$URL" ]; then
    URL="$(osascript -e 'text returned of (display dialog "Your hub address, for example https://air.your-tailnet.ts.net" default answer "https://" buttons {"Cancel", "Open"} default button "Open" with title "monas one")' 2>/dev/null)"
    [ -z "$URL" ] || [ "$URL" = "https://" ] && { rm -f "$SUPPORT/mode"; exit 0; }
    echo "$URL" > "$SUPPORT/hub-url"
  fi
  exec "$VENV/bin/python" -m monas client --url "$URL"
fi

# Hub computer: keep the hub running in the background (and at every login), then show a window on it.
hub_up() { curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; }
if ! hub_up; then
  cat > "$PLIST" <<PLISTXML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array>
    <string>$VENV/bin/python</string><string>-m</string><string>monas</string>
    <string>serve</string><string>--port</string><string>$PORT</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict></plist>
PLISTXML
  launchctl bootout "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true
  if ! launchctl bootstrap "gui/$(id -u)" "$PLIST" >/dev/null 2>&1; then
    # Fallback without launchd: a loop, so the hub comes back after an in-app update restarts it.
    nohup bash -c 'while true; do "$0" -m monas serve --port "$1"; sleep 1; done' "$VENV/bin/python" "$PORT" >/dev/null 2>&1 &
  fi
  for _ in $(seq 1 40); do hub_up && break; sleep 0.5; done
  hub_up || fail "The hub did not start. Details are in ~/Library/Logs/monas.log"
fi
exec "$VENV/bin/python" -m monas client --url "http://127.0.0.1:$PORT"
