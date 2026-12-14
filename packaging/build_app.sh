#!/bin/bash
# Builds dist/"monas one.app" and dist/monas-one-app.zip from this repository. Works on macOS and Linux.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"
APP="monas one.app"
OUT="$ROOT/dist/$APP"
rm -rf "$ROOT/dist" && mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources/monas-one"

# The source the launcher installs from (no tests, caches or build output).
tar -C "$ROOT" --exclude='./dist' --exclude='./.venv' --exclude='./tests' --exclude='__pycache__' \
    --exclude='.pytest_cache' --exclude='*.egg-info' --exclude='./build' -cf - . | tar -C "$OUT/Contents/Resources/monas-one" -xf -
echo "$VERSION" > "$OUT/Contents/Resources/VERSION"
python3 packaging/make_icns.py packaging/brand "$OUT/Contents/Resources/AppIcon.icns"

cp packaging/launcher.sh "$OUT/Contents/MacOS/monas"
chmod +x "$OUT/Contents/MacOS/monas"

cat > "$OUT/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>monas one</string>
  <key>CFBundleDisplayName</key><string>monas one</string>
  <key>CFBundleIdentifier</key><string>dev.monas.one</string>
  <key>CFBundleExecutable</key><string>monas</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST

echo "Built $OUT"
if command -v ditto >/dev/null 2>&1; then
  (cd "$ROOT/dist" && ditto -c -k --keepParent "$APP" monas-one-app.zip)
else
  (cd "$ROOT/dist" && zip -qry monas-one-app.zip "$APP")
fi
echo "Built $ROOT/dist/monas-one-app.zip"

# The wheel and checksums for in-app updates: attach both to a GitHub release.
if python3 -m build --version >/dev/null 2>&1; then
  python3 -m build --wheel --outdir "$ROOT/dist" "$ROOT" >/dev/null
else
  python3 -m pip wheel "$ROOT" --no-deps -w "$ROOT/dist" >/dev/null
fi
(cd "$ROOT/dist" && { sha256sum monas_one-*.whl 2>/dev/null || shasum -a 256 monas_one-*.whl; } > SHA256SUMS)
echo "Built wheel and $ROOT/dist/SHA256SUMS"
