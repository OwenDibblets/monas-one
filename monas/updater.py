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

PINNED_REPO = "OwenDibblets/monas-one"   # the only update source; it cannot be changed at run time
HEALTHY_WITHIN_S = 60
MAX_UNHEALTHY_STARTS = 2
REPO_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,98})/[A-Za-z0-9_.-]{1,100}$")
WHEEL_RE = re.compile(r"^monas_one-(?P<ver>[0-9][0-9A-Za-z.+!_-]*?)-py3-none-any\.whl$")
ALLOWED_HOSTS = {"github.com", "api.github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"}
MAX_WHEEL_BYTES = 100 * 1024 * 1024
PIP_TIMEOUT_S = 180
RESTART_DELAY_S = 1.5


class UpdateError(Exception):
    pass


_VERSION_RE = re.compile(
    r"^(?P<rel>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre>alpha|a|beta|b|preview|pre|rc|c)[-_.]?(?P<pren>\d*))?"
    r"(?:[-_.]?(?P<post>post|rev|r)[-_.]?(?P<postn>\d*))?"
    r"(?:[-_.]?dev[-_.]?(?P<devn>\d*))?$")
_PRE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}
_INF = float("inf")


def parse_version(v: str) -> tuple:
    """Sort key for versions like 0.6.0, 0.6.0rc1, 0.6.0.post1, 0.6.0.dev2 (PEP 440 order, no dependency)."""
    text = (v or "").strip().lower().lstrip("v").split("+")[0]
    m = _VERSION_RE.match(text)
    if not m:
        raise UpdateError(f"unreadable version: {v!r}")
    nums = [int(x) for x in m.group("rel").split(".")]
    while len(nums) > 1 and nums[-1] == 0:
        nums.pop()
    pre = (_PRE_RANK[m.group("pre")], int(m.group("pren") or 0)) if m.group("pre") else None
    post = int(m.group("postn") or 0) if m.group("post") else None
    dev = int(m.group("devn") or 0) if m.group("devn") is not None else None
    # A bare .devN of a release sorts before that release's pre-releases.
    pre_key = (-1, 0) if pre is None and post is None and dev is not None else (pre if pre else (_INF, 0))
    return (tuple(nums), pre_key, -1 if post is None else post, _INF if dev is None else dev)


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
                 installer: Optional[Callable[[Path], None]] = None, repo: str = PINNED_REPO):
        self.repo = repo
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
        return {"repo": self.repo, "pinned": True, "current": self.current, "last": self._last or d.get("last") or {}}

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

    async def _get(self, client: httpx.AsyncClient, url: str, limit: Optional[int] = None) -> bytes:
        """GET with every redirect hop checked. The body is cut off as soon as it passes `limit`."""
        limit = MAX_WHEEL_BYTES if limit is None else limit
        for _ in range(6):
            _check_url(url)
            async with client.stream("GET", url) as r:
                if r.is_redirect:
                    url = str(httpx.URL(url).join(r.headers.get("location", "")))
                    continue
                if r.status_code != 200:
                    raise UpdateError(f"GitHub answered {r.status_code}")
                try:
                    declared = int(r.headers.get("content-length") or 0)
                except ValueError:
                    declared = 0
                if declared > limit:
                    raise UpdateError("download too large")
                body = bytearray()
                async for piece in r.aiter_bytes():
                    body += piece
                    if len(body) > limit:
                        raise UpdateError("download too large")
                return bytes(body)
        raise UpdateError("too many redirects")

    async def check(self) -> dict:
        out = {"current": self.current, "latest": None, "available": False, "notes": "", "asset_url": None,
               "sha256": None, "checked_at": time.time(), "error": None}
        try:
            repo = self.repo
            if not REPO_RE.match(repo):
                raise UpdateError("no update source set")
            async with self._client() as c:
                rel = json.loads(await self._get(c, f"https://api.github.com/repos/{repo}/releases/latest", 2_000_000))
                if not isinstance(rel, dict) or not isinstance(rel.get("assets") or [], list):
                    raise UpdateError("the release information was not in the expected shape")
                assets = [a for a in (rel.get("assets") or []) if isinstance(a, dict)]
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
                    text = (await self._get(c, sums.get("browser_download_url") or "", 1_000_000)).decode("utf-8", "replace")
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
        except Exception as e:  # odd release data (for example absurdly nested JSON)
            out["error"] = f"could not read the release information ({type(e).__name__})"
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
            name = f"monas_one-{info['latest']}-py3-none-any.whl"
            m = WHEEL_RE.match(name)
            if not m or not is_newer(m.group("ver"), self.current):
                return {"ok": False, "error": "wheel version is not higher than the installed one; update refused"}
            try:
                async with self._client() as c:
                    data = await self._get(c, info["asset_url"])
                if hashlib.sha256(data).hexdigest() != info["sha256"]:
                    return {"ok": False, "error": "checksum mismatch; update refused"}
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

    # ---- start-up health watchdog -----------------------------------
    @property
    def marker_path(self) -> Path:
        return self.data_dir / "boot.json"

    def _read_marker(self) -> dict:
        try:
            d = json.loads(self.marker_path.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError, RecursionError):
            return {}

    def _write_marker(self, d: dict) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.marker_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        os.replace(tmp, self.marker_path)

    async def begin_start(self, restart: bool = True) -> dict:
        """Call once when the process starts. Writes the start marker (healthy=false until mark_healthy).

        If the last two starts of this version never became healthy and an update was applied, the
        previous wheel is installed again and the process is asked to restart.
        """
        prior = self._read_marker()
        count = prior.get("unhealthy_starts")
        if type(count) is not int or count < 0:  # a wrong-typed value in the marker counts as 0
            count = 0
        bad = count + 1 if prior and not prior.get("healthy") else 0
        if bad >= MAX_UNHEALTHY_STARTS and prior.get("version") == self.current and self._can_auto_rollback():
            out = await self.rollback(restart=restart)
            if out.get("ok"):
                self._write({"previous_wheel": None})  # never auto-roll forward onto the wheel that failed
                self._write_marker({"version": out["installed"], "healthy": False, "unhealthy_starts": 0,
                                    "started_at": time.time(), "rolled_back_from": self.current})
                return {"action": "rolled_back", **out}
        self._write_marker({"version": self.current, "healthy": False, "unhealthy_starts": bad,
                            "started_at": time.time()})
        return {"action": "started", "unhealthy_starts": bad}

    def _can_auto_rollback(self) -> bool:
        try:
            d = json.loads(self.settings_path.read_text())
        except (OSError, ValueError):
            return False
        if not isinstance(d, dict):
            return False
        inst, prev = str(d.get("installed_wheel") or ""), str(d.get("previous_wheel") or "")
        m, pm = WHEEL_RE.match(inst), WHEEL_RE.match(prev)
        if not (m and pm and m.group("ver") == self.current and Path(prev).name == prev
                and (self.wheel_dir / prev).exists()):
            return False
        try:
            return parse_version(pm.group("ver")) < parse_version(self.current)
        except UpdateError:
            return False

    def mark_healthy(self) -> None:
        d = self._read_marker()
        d.update(version=self.current, healthy=True, unhealthy_starts=0, healthy_at=time.time())
        self._write_marker(d)

    async def watch_health(self, check: Callable[[], "asyncio.Future | object"], timeout: float = HEALTHY_WITHIN_S,
                           interval: float = 1.0) -> bool:
        """Poll `check` (an async callable returning True when /api/status answers) until healthy or timeout."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if await check():
                    self.mark_healthy()
                    return True
            except Exception:
                pass
            await asyncio.sleep(interval)
        return False

    def _schedule_exit(self) -> None:
        t = threading.Timer(RESTART_DELAY_S, os._exit, args=(0,))
        t.daemon = True
        t.start()
