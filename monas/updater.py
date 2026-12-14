"""Self-update from GitHub Releases.

check() looks at the latest release of a configured GitHub repo. apply() (only ever called explicitly)
downloads the wheel, verifies its SHA-256, and pip-installs it (no dependencies) into the running venv.
Nothing else is executed. Downloads are limited to https on github.com, api.github.com and
objects.githubusercontent.com, and every redirect hop is checked. Tokens are never stored or logged.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

import httpx

REPO_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,98})/[A-Za-z0-9_.-]{1,100}$")
WHEEL_RE = re.compile(r"^monas_one-(?P<ver>[0-9][0-9A-Za-z.+!_-]*?)-py3-none-any\.whl$")
ALLOWED_HOSTS = {"github.com", "api.github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"}
MAX_WHEEL_BYTES = 100 * 1024 * 1024
PIP_TIMEOUT_S = 180
RESTART_DELAY_S = 1.5


class UpdateError(Exception):
    pass


def parse_version(v: str) -> tuple:
    """Numeric comparison key. Leading 'v' ignored; pre-release suffixes sort before the final release."""
    v = (v or "").strip().lstrip("vV").split("+")[0]
    m = re.match(r"^(\d+(?:\.\d+)*)(.*)$", v)
    if not m:
        raise UpdateError(f"unreadable version: {v!r}")
    nums = [int(x) for x in m.group(1).split(".")]
    while len(nums) > 1 and nums[-1] == 0:
        nums.pop()
    pre = m.group(2)
    return (tuple(nums), 0 if pre else 1, pre)


def is_newer(latest: str, current: str) -> bool:
    return parse_version(latest) > parse_version(current)


def _check_url(url: str) -> None:
    u = urlparse(url)
    if u.scheme != "https" or (u.hostname or "").lower() not in ALLOWED_HOSTS or u.username or u.password:
        raise UpdateError("download refused: only https on github.com is allowed")


def _default_installer(wheel: Path) -> None:
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--upgrade", "--no-deps", "--disable-pip-version-check", str(wheel)],
        capture_output=True, text=True, timeout=PIP_TIMEOUT_S,
    )
    if r.returncode != 0:
        raise UpdateError("pip install failed: " + (r.stderr or r.stdout)[-400:])


class Updater:
    def __init__(self, data_dir, current_version: str, transport: Optional[httpx.AsyncBaseTransport] = None,
                 installer: Optional[Callable[[Path], None]] = None):
        self.data_dir = Path(data_dir)
        self.current = current_version
        self.transport = transport
        self.installer = installer or _default_installer
        self.settings_path = self.data_dir / "update.json"
        self.wheel_dir = self.data_dir / "update"
        self._last: dict = {}
        self._lock = asyncio.Lock()

    # ---- settings -------------------------------------------------
    def settings(self) -> dict:
        try:
            d = json.loads(self.settings_path.read_text())
        except (OSError, ValueError):
            d = {}
        repo = d.get("repo") if isinstance(d.get("repo"), str) and REPO_RE.match(d["repo"]) else ""
        return {"repo": repo, "current": self.current, "last": self._last or d.get("last") or {}}

    def set_source(self, repo: str) -> dict:
        repo = (repo or "").strip()
        if repo and not REPO_RE.match(repo):
            raise ValueError("repo must look like owner/repo")
        self._write({"repo": repo})
        self._last = {}
        return self.settings()

    def _write(self, patch: dict) -> None:
        try:
            d = json.loads(self.settings_path.read_text())
        except (OSError, ValueError):
            d = {}
        d.update(patch)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.settings_path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(d, f)
        os.replace(tmp, self.settings_path)
        os.chmod(self.settings_path, 0o600)

    # ---- network --------------------------------------------------
    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport, timeout=30.0, follow_redirects=False,
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "monas-updater"})

    async def _get(self, client: httpx.AsyncClient, url: str, limit: int = MAX_WHEEL_BYTES) -> httpx.Response:
        for _ in range(6):
            _check_url(url)
            r = await client.get(url)
            if r.is_redirect:
                url = str(httpx.URL(url).join(r.headers.get("location", "")))
                continue
            if r.status_code != 200:
                raise UpdateError(f"GitHub answered {r.status_code}")
            if len(r.content) > limit:
                raise UpdateError("download too large")
            return r
        raise UpdateError("too many redirects")

    async def check(self) -> dict:
        out = {"current": self.current, "latest": None, "available": False, "notes": "", "asset_url": None,
               "sha256": None, "checked_at": time.time(), "error": None}
        try:
            repo = self.settings()["repo"]
            if not repo:
                raise UpdateError("no update source set")
            async with self._client() as c:
                rel = (await self._get(c, f"https://api.github.com/repos/{repo}/releases/latest")).json()
                assets = rel.get("assets") or []
                wheel = None
                for a in assets:
                    m = WHEEL_RE.match(str(a.get("name", "")))
                    if m:
                        wheel, ver = a, m.group("ver")
                        break
                if not wheel:
                    raise UpdateError("latest release has no monas_one wheel")
                url = wheel.get("browser_download_url") or ""
                _check_url(url)
                digest = str(wheel.get("digest") or "")
                sha = digest.split(":", 1)[1].lower() if digest.lower().startswith("sha256:") else None
                if not sha:
                    sums = next((a for a in assets if a.get("name") == "SHA256SUMS"), None)
                    if not sums:
                        raise UpdateError("latest release has no SHA256SUMS")
                    text = (await self._get(c, sums.get("browser_download_url") or "", 1_000_000)).text
                    for line in text.splitlines():
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].lstrip("*") == wheel["name"]:
                            sha = parts[0].lower()
                    if not sha:
                        raise UpdateError("wheel not listed in SHA256SUMS")
                if not re.fullmatch(r"[0-9a-f]{64}", sha):
                    raise UpdateError("bad sha256 in release")
                out.update(latest=ver, asset_url=url, sha256=sha, notes=str(rel.get("body") or "")[:4000],
                           available=is_newer(ver, self.current))
        except UpdateError as e:
            out["error"] = str(e)
        except (httpx.HTTPError, ValueError) as e:
            out["error"] = f"could not check for updates ({type(e).__name__})"
        self._last = out
        return out

    # ---- apply / rollback ----------------------------------------
    async def apply(self, restart: bool = False) -> dict:
        async with self._lock:
            info = await self.check()
            if info["error"]:
                return {"ok": False, "error": info["error"]}
            if not info["available"]:
                return {"ok": False, "error": "already up to date", "installed": self.current}
            try:
                async with self._client() as c:
                    data = (await self._get(c, info["asset_url"])).content
                if hashlib.sha256(data).hexdigest() != info["sha256"]:
                    return {"ok": False, "error": "checksum mismatch; update refused"}
                name = f"monas_one-{info['latest']}-py3-none-any.whl"
                self.wheel_dir.mkdir(parents=True, exist_ok=True)
                new = self.wheel_dir / name
                new.write_bytes(data)
                await asyncio.to_thread(self._install, new)
            except UpdateError as e:
                return {"ok": False, "error": str(e)}
            except subprocess.TimeoutExpired:
                return {"ok": False, "error": "install timed out"}
            except (httpx.HTTPError, OSError) as e:
                return {"ok": False, "error": f"update failed ({type(e).__name__})"}
            self._write({"previous_wheel": self._write_prev(), "installed_wheel": name})
            if restart:
                self._schedule_exit()
            return {"ok": True, "installed": info["latest"], "restart_in_s": RESTART_DELAY_S if restart else None}

    def _install(self, wheel: Path) -> None:
        self.installer(wheel)

    def _write_prev(self) -> Optional[str]:
        # The wheel installed before this one stays on disk (we only keep the two newest) for rollback.
        try:
            d = json.loads(self.settings_path.read_text())
        except (OSError, ValueError):
            d = {}
        prev = d.get("installed_wheel")
        wheels = sorted(self.wheel_dir.glob("monas_one-*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in wheels[2:]:
            old.unlink(missing_ok=True)
        return prev if prev and (self.wheel_dir / prev).exists() else None

    async def rollback(self, restart: bool = False) -> dict:
        try:
            d = json.loads(self.settings_path.read_text())
        except (OSError, ValueError):
            d = {}
        prev = d.get("previous_wheel")
        if not prev or Path(prev).name != prev or not WHEEL_RE.match(prev) or not (self.wheel_dir / prev).exists():
            return {"ok": False, "error": "no previous version kept"}
        try:
            await asyncio.to_thread(self._install, self.wheel_dir / prev)
        except (UpdateError, subprocess.TimeoutExpired, OSError) as e:
            return {"ok": False, "error": str(e) or "rollback failed"}
        self._write({"previous_wheel": d.get("installed_wheel"), "installed_wheel": prev})
        if restart:
            self._schedule_exit()
        return {"ok": True, "installed": WHEEL_RE.match(prev).group("ver"),
                "restart_in_s": RESTART_DELAY_S if restart else None}

    def _schedule_exit(self) -> None:
        t = threading.Timer(RESTART_DELAY_S, os._exit, args=(0,))
        t.daemon = True
        t.start()
