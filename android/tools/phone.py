#!/usr/bin/env python3
"""Everything on the phone's screens, from the PC (docs/REMOTE.md).

One or several phones on adb (USB, or `adb connect`): the app and its hosted
mode, the settings, the guided scan's buttons, the scans kept on the phone,
and a live run of the engine on this PC (easyscanner-host in WSL). Python 3.10,
the standard library alone.

  python phone.py phones                    the phones attached: number, serial, what each does
  python phone.py up                        app in front, hosted mode on, camera locked
  python phone.py -p SERIAL number 2        its number, large on its screen
  python phone.py -p all up                 every phone at once
  python phone.py -p 2 live --out runs      stream phone 2 into the engine on this PC
  python phone.py -p 2 engine SCAN_START    a command for that engine
  python phone.py scan press board_ok       a button of the phone's own scan screen

-p picks the phone: its number, its serial, or all; left out, the only one.
Every command prints JSON or plain lines and exits 1 when a phone refused.
"""

import argparse
import base64
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

APP = "com.rawmechatronics.easyscanner"
AUTHORITY = f"content://{APP}.remote"
# where the scans of a live run and the pulled ones go unless told
HOME = Path.home() / "EasyScanner"
# a live run's control port: this plus the phone's number (0 without one)
CONTROL = 8190
WSL = "Ubuntu-24.04"
HOST_SETUP = (
    'export PATH="$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" '
    "LD_LIBRARY_PATH=/opt/opencv-4.14.0/lib PKG_CONFIG_PATH=/opt/opencv-4.14.0/lib/pkgconfig "
    'CARGO_TARGET_DIR="$HOME/target/e2e"; '
)
CORE = Path(__file__).resolve().parent.parent / "core"


class Refused(Exception):
    """What could not be done, for a person."""


def adb_exe():
    found = shutil.which("adb") or os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe")
    if not os.path.exists(found):
        raise Refused("adb is not on the PATH")
    return found


class Phone:
    def __init__(self, serial):
        self.serial = serial
        self._number = None

    # ── adb ──

    def adb(self, *args, timeout=30, binary=False):
        r = subprocess.run([adb_exe(), "-s", self.serial, *args], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        if r.returncode:
            raise Refused(f"adb {' '.join(args)[:80]}: {(r.stderr or r.stdout).decode('utf8', 'replace').strip()[-300:]}")
        return r.stdout if binary else r.stdout.decode("utf8", "replace")

    def shell(self, command, **kw):
        return self.adb("shell", command, **kw)

    def call(self, method, timeout=30, **args):
        """A call of the app's RemoteControl; its answer."""
        arg = "b64:" + base64.b64encode(json.dumps(args).encode()).decode()
        out = self.shell(f"content call --uri {AUTHORITY} --method {method} --arg {arg}", timeout=timeout)
        m = re.search(r"b64=([A-Za-z0-9+/=]+)", out)
        if not m:
            hint = " (an app from before the remote control? install this one)" if "null" in out or "Could not find provider" in out else ""
            raise Refused(f"no answer from the app{hint}: {out.strip()[-200:]}")
        a = json.loads(base64.b64decode(m.group(1)))
        if "error" in a:
            raise Refused(a["error"])
        return a["ok"]

    # ── the app ──

    def state(self):
        return self.call("state")

    @property
    def number(self):
        if self._number is None:
            self._number = self.state().get("phone_number") or 0
        return self._number

    @property
    def tag(self):
        """The phone in a file's name: its number, else its serial (over Wi-Fi an address, whose colon Windows takes for more than a name)."""
        return str(self.number) if self.number else re.sub(r"[^\w.-]", "_", self.serial)

    @property
    def name(self):
        return f"phone {self.number}" if self.number else self.serial

    def wait(self, test, what, seconds=20):
        """The state once `test` holds."""
        until = time.monotonic() + seconds
        while True:
            s = self.state()
            if test(s):
                return s
            if time.monotonic() > until:
                raise Refused(f"{what} did not come within {seconds} s; hosted: {json.dumps(s['hosted'])}, front: {s['front']}")
            time.sleep(0.4)

    def unfinished(self):
        """What the app holds that would be lost if it stopped now, in words; None when nothing."""
        s = self.state()
        scan, hosted = s["scan"] or {}, s["hosted"]
        if scan.get("session"):
            return f"scan {scan['session']} is open"
        # the expert tools scan without a session: the cloud is in memory until it is exported
        if scan.get("scanning") or (scan.get("expert") and (scan.get("numbers") or {}).get("cloud_raw")):
            return "a cloud that was not exported is in memory"
        if hosted["url"]:
            h = self.http("GET", "/status")
            if h.get("recording"):
                return f"recording {h['recording'].get('rec_id')} is open"
            if h.get("stream"):
                return "a stream is open"
        return None

    def to_front(self):
        """The app on the phone's screen: awake, past a lock screen that needs no PIN."""
        s = self.state()
        if s["front"]:
            return s
        self.shell("input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard")
        self.shell(f"am start -W -n {APP}/.MainActivity")
        try:
            return self.wait(lambda s: s["front"], "the app's screen", 15)
        except Refused as e:
            raise Refused(f"{e} (a PIN on the lock screen, or a dialog, has to be dealt with on the phone)") from None

    def hosted_on(self, camera=None):
        s = self.state()
        if not s["hosted"]["on"]:
            self.to_front()
        self.call("hosted", on=True, **({"camera": camera} if camera else {}))
        s = self.wait(lambda s: s["hosted"]["url"] and s["hosted"]["camera"] == "ready", "the hosted mode")
        return s["hosted"]["url"]

    def url(self):
        u = self.state()["hosted"]["url"]
        if not u:
            raise Refused("the hosted mode is off: phone.py up")
        return u

    # ── the hosted mode's HTTP ──

    def http(self, method, path, body=None, timeout=30, raw=False):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url() + path, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                b = r.read()
                return b if raw else json.loads(b)
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf8", "replace")
            try:
                text = json.loads(text)["error"]
            except (ValueError, KeyError):
                pass
            raise Refused(f"{method} {path}: {e.code} {text}") from None
        except OSError as e:
            raise Refused(f"{method} {path}: {e}") from None

    def lock(self, hint=None):
        try:
            return self.http("POST", "/lock", hint or {})
        except Refused as e:
            # an autofocus that did not end the first time often does the second
            if " 503 " not in str(e):
                raise
            return self.http("POST", "/lock", hint or {})

    def preview(self):
        """One JPEG of the preview, which /preview streams one after another."""
        with urllib.request.urlopen(self.url() + "/preview", timeout=10) as r:
            b = b""
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    raise Refused("the preview ended without a picture")
                b += chunk
                a = b.find(b"\xff\xd8")
                e = b.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                if e >= 0:
                    return b[a : e + 2]


def attached():
    out = subprocess.run([adb_exe(), "devices"], capture_output=True, text=True, timeout=30).stdout
    lines = [l.split("\t") for l in out.splitlines()[1:] if "\t" in l]
    for serial, what in lines:
        if what != "device":
            print(f"{serial}: {what} (allow this PC on the phone's screen)", file=sys.stderr)
    return [Phone(s) for s, what in lines if what == "device"]


def pick(which):
    """The phones `-p` means."""
    phones = attached()
    if not phones:
        raise Refused("no phone on adb")
    if which is None:
        if len(phones) > 1:
            raise Refused(f"{len(phones)} phones are attached: -p <number>, -p <serial> or -p all")
        return phones
    if which == "all":
        return phones
    for p in phones:
        if p.serial == which:
            return [p]
    if not which.isdigit():
        raise Refused(f"no phone {which}: {', '.join(p.serial for p in phones)}")

    def number(p):
        try:
            return p.number
        except Refused:
            return None

    with ThreadPoolExecutor(8) as ex:
        numbers = list(ex.map(number, phones))
    hits = [p for p, n in zip(phones, numbers) if n == int(which)]
    if len(hits) != 1:
        have = ", ".join(f"{p.serial}={n or 'none'}" for p, n in zip(phones, numbers))
        raise Refused(f"{'no phone has' if not hits else 'several phones have'} the number {which}: {have}")
    return hits


def pairs(items):
    """`key=value` words: true, false and numbers as such, the rest as text."""
    out = {}
    for i in items:
        k, eq, v = i.partition("=")
        if not eq:
            raise Refused(f"{i}: key=value")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def show(o):
    print(o if isinstance(o, str) else json.dumps(o, indent=2, ensure_ascii=False))


# ── commands ────────────────────────────────────────────────────────────────


def cmd_status(p, a):
    s = p.state()
    if s["hosted"]["url"]:
        s["hosted_status"] = p.http("GET", "/status")
    return s


def cmd_number(p, a):
    p.call("set", phone_number=a.n)
    return f"{p.serial} is phone {a.n}" if a.n else f"{p.serial} has no number"


def cmd_up(p, a):
    url = p.hosted_on(a.camera)
    out = {"phone": p.number or None, "url": url}
    if not a.no_lock and p.http("GET", "/status")["mode"] != "locked":
        out["profile"] = p.lock()["profile"]
    return out


def cmd_down(p, a):
    p.call("hosted", on=False)
    return "hosted mode off"


def cmd_layer(p, a):
    p.call("layer", look=a.look)
    return f"the scan over its picture: {a.look}"


def cmd_open(p, a):
    p.to_front()
    return p.call("open", screen=a.screen)


def cmd_app(p, a):
    if a.what == "install" and not a.apk:
        raise Refused("app install <apk>")
    # each of these ends the app where it stands
    if a.what != "start" and not a.yes:
        try:
            lost = p.unfinished()
        except Refused:
            # an app from before the remote control, or none: nothing to ask, and installing is how it gets one
            if a.what != "install":
                raise
            lost = None
        if lost:
            raise Refused(f"{lost} and would be cut off: finish it, or --yes")
    if a.what == "install":
        # over the app: its calibrations and scans stay
        return p.adb("install", "-r", a.apk, timeout=300).strip().splitlines()[-1]
    if a.what in ("stop", "restart"):
        p.shell(f"am force-stop {APP}")
        if a.what == "stop":
            return "stopped"
    return {"front": p.to_front()["front"]}


def cmd_grant(p, a):
    p.shell(f"pm grant {APP} android.permission.CAMERA")
    # asked for since Android 13; before it an app may notify
    if int(p.shell("getprop ro.build.version.sdk")) >= 33:
        p.shell(f"pm grant {APP} android.permission.POST_NOTIFICATIONS")
    return "camera and notifications allowed"


def cmd_settings(p, a):
    s = p.call("settings")
    unknown = [k for k in a.keys if k not in s]
    if unknown:
        raise Refused(f"no setting {', '.join(unknown)}")
    if a.keys:
        return {k: s[k] for k in a.keys}
    return "\n".join(f"{k} = {json.dumps(v['value'])}" + (f"   (default {v['default']})" if "default" in v else "") for k, v in s.items())


def cmd_set(p, a):
    return p.call("set", **pairs(a.pairs))


def cmd_board(p, a):
    return p.call("board", paper=a.paper)


def cmd_config(p, a):
    return p.call("engine_config")


def cmd_lock(p, a):
    hint = {"exposure_ns": round(a.exposure_ms * 1e6)} if a.exposure_ms else {"iso": a.iso} if a.iso else {}
    return p.lock(hint)


def cmd_unlock(p, a):
    return p.http("POST", "/unlock", {})


def cmd_profile(p, a):
    return p.http("POST", "/profile", pairs(a.pairs))


def out_file(p, path, several):
    """`path`, with the phone's number in its name when several write one."""
    f = Path(path)
    if several:
        f = f.with_name(f"{f.stem}-{p.tag}{f.suffix}")
    f.parent.mkdir(parents=True, exist_ok=True)
    return f


def cmd_preview(p, a):
    f = out_file(p, a.out, a.several)
    f.write_bytes(p.preview())
    return str(f)


def cmd_screen(p, a):
    f = out_file(p, a.out, a.several)
    f.write_bytes(p.adb("exec-out", "screencap", "-p", binary=True))
    return str(f)


def cmd_tap(p, a):
    p.shell(f"input tap {a.x} {a.y}")
    return "tapped"


def scan_text(s):
    acts = "  ".join(x["id"] if x["enabled"] else f"({x['id']})" for x in s["actions"])
    return "\n".join(filter(None, [f"[{s['step']}] {s['title']}", s["readout"], f"session {s['session']}" if s["session"] else None, f"actions: {acts}"]))


# the buttons whose effect cannot be taken back, and what goes
LOSES = {
    "discard": "deletes the scan that is open",
    "recalibrate": "closes the scan and voids this calibration",
    "clear": "drops the cloud, exported or not",
    "forget_k": "deletes the camera's calibration",
    "forget_plane": "deletes the laser plane",
}


def cmd_scan(p, a):
    if a.what == "state":
        s = p.state()["scan"]
        if s is None:
            raise Refused("the scan screen is not open: phone.py open scan")
        return s if a.json else scan_text(s)
    if a.what == "press":
        if a.arg in LOSES and not a.yes:
            raise Refused(f"{a.arg} {LOSES[a.arg]}: --yes")
        s = p.call("act", action=a.arg)
        return s if a.json else scan_text(s)
    s = p.wait(lambda s: s["scan"] and s["scan"]["step"] == a.arg, f"the step {a.arg}", a.seconds)["scan"]
    return s if a.json else scan_text(s)


def cmd_scans(p, a):
    all_ = p.call("scans", timeout=120)
    if a.what == "list":
        return "\n".join(
            f"{s['name']}  {(s['points'] or 0):>9} points  {s['photos']:>3} photos  {s['bytes'] / 1e6:8.1f} MB"
            f"{'  raw' if s['raw'] else ''}{'  open' if s['open'] else ''}{'' if s['copied'] else '  not copied'}"
            for s in all_
        ) or "no scans"
    if not a.name:
        raise Refused(f"scans {a.what} <name>")
    s = next((s for s in all_ if s["name"] == a.name), None)
    if s is None:
        raise Refused(f"no scan {a.name}")
    if a.what == "delete":
        if not a.yes:
            raise Refused(f"scan {a.name} ({s['bytes'] / 1e6:.1f} MB) would be gone for good from the phone: --yes")
        return p.call("delete_scan", name=a.name)
    dest = Path(a.to or HOME / "scans") / p.tag
    dest.mkdir(parents=True, exist_ok=True)
    for path in [s["path"], *s["raw"]]:
        # adb reads the app's folder on the shared storage by its /sdcard name
        p.adb("pull", path.replace("/storage/emulated/0/", "/sdcard/"), str(dest), timeout=1800)
    return str(dest / Path(s["path"]).name)


# ── the engine on this PC ───────────────────────────────────────────────────


def wsl_path(p):
    p = str(Path(p).resolve())
    return f"/mnt/{p[0].lower()}{p[2:]}".replace("\\", "/") if p[1:2] == ":" else p


def control_port(p):
    return CONTROL + (p.number or 0)


def alone_with_number(p):
    """A live run is found by its phone's number: refused when another phone attached has the same one, or neither has any."""
    for q in attached():
        if q.serial == p.serial:
            continue
        try:
            same = (q.number or 0) == (p.number or 0)
        except Refused:
            continue
        if same:
            raise Refused(f"{p.serial} and {q.serial} {f'both have the number {p.number}' if p.number else 'have no number'}: phone.py -p <serial> number <n>")


def cmd_live(p, a):
    """easyscanner-host live, with the phone's own settings as its engine's configuration."""
    alone_with_number(p)
    url = p.hosted_on()
    if p.http("GET", "/status")["mode"] != "locked":
        p.lock()
    out = Path(a.out or HOME / "live")
    out.mkdir(parents=True, exist_ok=True)
    config = out / f"engine-config-{p.tag}.json"
    config.write_text(json.dumps(p.call("engine_config"), indent=2), encoding="utf8")
    args = ["live", url, "--out", wsl_path(out), "--config", wsl_path(config), "--control", str(control_port(p)), "--no-stdin", *a.host_args]
    if "--adjust" not in a.host_args:
        args += ["--adjust", "live"]
    script = HOST_SETUP
    if a.build:
        script += f"cd {wsl_path(CORE)} && cargo build --release -p easyscanner-host && "
    script += 'exec "$CARGO_TARGET_DIR/release/easyscanner-host" ' + " ".join("'" + x.replace("'", "'\\''") + "'" for x in args)
    print(f"{p.name}: engine on 127.0.0.1:{control_port(p)}; captures in {out}", file=sys.stderr, flush=True)
    # -e: the script reaches bash as it is, not through another shell first
    r = subprocess.run(["wsl.exe", "-d", WSL, "-e", "bash", "-c", script], stdin=subprocess.DEVNULL)
    if r.returncode:
        raise Refused(f"easyscanner-host ended with {r.returncode}" + ("" if a.build else " (not built yet? live --build)"))
    return "the stream is over"


def cmd_engine(p, a):
    alone_with_number(p)
    line = " ".join(a.line)
    try:
        with socket.create_connection(("127.0.0.1", control_port(p)), timeout=5) as s:
            s.settimeout(90)
            s.sendall((line + "\n").encode())
            with s.makefile("r", encoding="utf8") as f:
                a_ = json.loads(f.readline())
    except (OSError, ValueError) as e:
        raise Refused(f"no live run of {p.name} on 127.0.0.1:{control_port(p)}: phone.py live ({e})") from None
    if "error" in a_:
        raise Refused(a_["error"])
    return a_["ok"]


def cmd_phones(a):
    def line(p):
        try:
            s = p.state()
            h = s["hosted"]
            does = f"hosted {h['url'] or h['problem']}" if h["on"] else f"on screen: {s['front']}" if s["front"] else "app not in front"
            return f"{s['phone_number'] or '-':>3}  {p.serial}  {does}"
        except (Refused, subprocess.TimeoutExpired) as e:
            return f"  ?  {p.serial}  {e}"

    phones = attached()
    with ThreadPoolExecutor(8) as ex:
        print("\n".join(ex.map(line, phones)) or "no phone on adb")
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--phone", help="the phone's number, its serial, or all")
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    sub.add_parser("phones", help="the phones attached: number, serial, what each does")
    add("status", cmd_status, "all of it: screens, hosted mode, camera, battery, scan")
    s = add("number", cmd_number, "the number shown large on the phone's screen; 0: none")
    s.add_argument("n", type=int)
    s = add("up", cmd_up, "the app in front, the hosted mode on, the camera locked")
    s.add_argument("--camera", help="which of the phone's cameras (status lists them); hosted mode must be off to change it")
    s.add_argument("--no-lock", action="store_true")
    add("down", cmd_down, "the hosted mode off")
    s = add("open", cmd_open, "a screen of the app")
    s.add_argument("screen", choices=["scan", "hosted", "settings", "library"])
    s = add("layer", cmd_layer, "what is scanned of a room laid over the hosted screen's picture, while a PC streams")
    s.add_argument("look", choices=["model", "missing", "tint", "off"])
    s = add("app", cmd_app, "install <apk> over the app, start, stop, restart")
    s.add_argument("what", choices=["install", "start", "stop", "restart"])
    s.add_argument("apk", nargs="?")
    s.add_argument("--yes", action="store_true")
    add("grant", cmd_grant, "allow the app the camera and notifications (a phone it was just installed on)")
    s = add("settings", cmd_settings, "every setting, or those named with what they take")
    s.add_argument("keys", nargs="*")
    s = add("set", cmd_set, "key=value ...: settings, as the Settings screen would store them")
    s.add_argument("pairs", nargs="+")
    s = add("board", cmd_board, "the printed board, by its paper size")
    s.add_argument("paper", help="A4, A3, A2, A1 or A0")
    add("config", cmd_config, "the engine's configuration of the app's settings, as JSON")
    s = add("lock", cmd_lock, "meter, focus and lock the camera (hosted mode)")
    s.add_argument("--exposure-ms", type=float, help="this exposure, the ISO as bright")
    s.add_argument("--iso", type=int, help="this ISO, the exposure as bright")
    add("unlock", cmd_unlock, "back to metering")
    s = add("profile", cmd_profile, "exposure_ns=, iso=, focus_diopters=, torch=true|false")
    s.add_argument("pairs", nargs="+")
    s = add("preview", cmd_preview, "a JPEG of what the hosted camera sees")
    s.add_argument("out")
    s = add("screen", cmd_screen, "a PNG of the phone's screen")
    s.add_argument("out")
    s = add("tap", cmd_tap, "a tap on the screen, where nothing else reaches")
    s.add_argument("x", type=int)
    s.add_argument("y", type=int)
    s = add("scan", cmd_scan, "the phone's own scan screen: state, press <action>, wait <step>")
    s.add_argument("what", choices=["state", "press", "wait"])
    s.add_argument("arg", nargs="?")
    s.add_argument("--seconds", type=float, default=60, help="how long wait waits")
    s.add_argument("--json", action="store_true")
    s.add_argument("--yes", action="store_true")
    s = add("scans", cmd_scans, "the scans on the phone: list, pull <name>, delete <name>")
    s.add_argument("what", choices=["list", "pull", "delete"])
    s.add_argument("name", nargs="?")
    s.add_argument("--to", help=f"pull into this folder ({HOME / 'scans'})")
    s.add_argument("--yes", action="store_true")
    s = add("live", cmd_live, "stream the phone into the engine on this PC (easyscanner-host live in WSL)")
    s.add_argument("--out", help=f"where the captures go ({HOME / 'live'})")
    s.add_argument("--build", action="store_true", help="build the host first")
    s.add_argument("host_args", nargs=argparse.REMAINDER, help="after --: easyscanner-host live's own options")
    s = add("engine", cmd_engine, "status, end or an engine command for the live run")
    s.add_argument("line", nargs="+")
    return ap


def main():
    a = parser().parse_args()
    if a.command == "scan" and a.what != "state" and not a.arg:
        raise Refused(f"scan {a.what} <{'action' if a.what == 'press' else 'step'}>")
    if a.command == "live" and a.host_args[:1] == ["--"]:
        a.host_args = a.host_args[1:]
    if a.command == "phones":
        return cmd_phones(a)
    phones = pick(a.phone)
    a.several = len(phones) > 1
    if a.several and a.command == "number":
        raise Refused("one phone at a time has a number: -p <serial>")

    def one(p):
        try:
            return p, a.fn(p, a), None
        except (Refused, OSError, subprocess.TimeoutExpired) as e:
            # one phone's failure is its own: the others' answers are still told
            return p, None, str(e)

    with ThreadPoolExecutor(max(1, len(phones))) as ex:
        results = list(ex.map(one, phones))
    failed = 0
    for p, ok, error in results:
        if a.several:
            print(f"── {p.name}")
        if error is not None:
            failed = 1
            print(error, file=sys.stderr)
        else:
            show(ok)
    return failed


if __name__ == "__main__":
    # the read-outs hold signs a Windows console's code page may lack
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    sys.stderr.reconfigure(encoding="utf8", errors="replace")
    try:
        sys.exit(main())
    except Refused as e:
        print(e, file=sys.stderr)
        sys.exit(1)
