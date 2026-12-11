"""Users and sign-in with per-user encryption keys.

Users live in config.toml as [users.NAME] sections:
    password    = scrypt hash of the password (for checking it)
    public_key  = X25519 public key (the server seals results with it)
    private_key = the matching private key, encrypted with the user's password
They are written by `adduser.bat NAME`. config.toml is re-read when it changes, so new users and
passwords apply without a restart.

Cookies: ls_session = NAME.EXPIRY.SIGNATURE (the password hash is part of the signature, so a new
password signs that user out everywhere); ls_key = the user's private key, unlocked at sign-in and
wrapped with the server key. Only the user's browser holds it.
"""

import hashlib
import hmac
import re
import secrets
import threading
import time
import tomllib

from . import crypto
from .config import CONFIG_PATH, settings

USERNAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
COOKIE = "ls_session"
KEY_COOKIE = "ls_key"
SESSION_S = 30 * 86400
SECRET_PATH = settings.data_dir / "secret.key"

_lock = threading.Lock()
_write_lock = threading.Lock()
_cache: tuple[tuple[int, int], dict[str, dict]] = ((-1, -1), {})


def users() -> dict[str, dict]:
    """name -> {password, public_key, private_key}, re-read from config.toml whenever it changes."""
    global _cache
    st = CONFIG_PATH.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    with _lock:
        if _cache[0] != stamp:
            with open(CONFIG_PATH, "rb") as f:
                data = tomllib.load(f)
            _cache = (
                stamp,
                {
                    name: {k: str(sec.get(k, "")) for k in ("password", "public_key", "private_key")}
                    for name, sec in data.get("users", {}).items()
                    if USERNAME_RE.match(name) and isinstance(sec, dict) and sec.get("password")
                },
            )
        return _cache[1]


# ---------- passwords ----------


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${h.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, salt, h = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1)
    except ValueError:
        return False
    return hmac.compare_digest(got.hex(), h)


# ---------- sessions ----------


def server_secret() -> bytes:
    if not SECRET_PATH.exists():
        SECRET_PATH.parent.mkdir(parents=True, exist_ok=True)
        SECRET_PATH.write_text(secrets.token_hex(32), encoding="utf-8")
    return bytes.fromhex(SECRET_PATH.read_text(encoding="utf-8").strip())


def _sign(name: str, exp: int, pw_hash: str) -> str:
    return hmac.new(server_secret(), f"{name}|{exp}|{pw_hash}".encode(), hashlib.sha256).hexdigest()


def make_cookies(name: str, priv: bytes) -> dict[str, str]:
    exp = int(time.time()) + SESSION_S
    pw_hash = users()[name]["password"]
    return {
        COOKIE: f"{name}.{exp}.{_sign(name, exp, pw_hash)}",
        KEY_COOKIE: crypto.wrap_for_cookie(priv, server_secret(), f"{name}|{pw_hash}"),
    }


def user_from_cookie(value: str) -> str | None:
    try:
        name, exp_s, sig = value.split(".")
        exp = int(exp_s)
    except ValueError:
        return None
    u = users().get(name)
    if not u or exp < time.time() or not hmac.compare_digest(sig, _sign(name, exp, u["password"])):
        return None
    return name


def key_from_cookie(name: str, value: str) -> bytes | None:
    u = users().get(name)
    if not u or not value:
        return None
    return crypto.unwrap_from_cookie(value, server_secret(), f"{name}|{u['password']}")


def login(name: str, password: str) -> tuple[str, bytes] | None:
    """Checks the password and unlocks the user's private key. Returns (name, private_key)."""
    name = name.strip().lower()
    u = users().get(name)
    if not u or not check_password(password, u["password"]):
        return None
    if not u["private_key"]:
        # user created before encryption existed: make their keys now, with the password just typed
        public, private = crypto.new_keypair(password)
        _write_user(name, {**u, "public_key": public, "private_key": private})
        u = users()[name]
    return name, crypto.unlock_private_key(u["private_key"], password)


def public_key(name: str) -> str | None:
    u = users().get(name)
    return u["public_key"] if u and u["public_key"] else None


# ---------- managing users (adduser.bat / deluser.bat) ----------


def _invalidate() -> None:
    global _cache
    with _lock:
        _cache = ((-1, -1), {})


def _section_span(text: str, name: str) -> tuple[int, int] | None:
    m = re.compile(rf"^\[users\.{re.escape(name)}\]\s*$", re.M).search(text)
    if not m:
        return None
    end = re.compile(r"^\[", re.M).search(text, m.end())
    return m.start(), end.start() if end else len(text)


def _write_user(name: str, fields: dict[str, str]) -> None:
    body = f"[users.{name}]\n" + "".join(f'{k} = "{v}"\n' for k, v in fields.items() if v)
    with _write_lock:
        text = CONFIG_PATH.read_text(encoding="utf-8")
        span = _section_span(text, name)
        if span is None:
            text = text.rstrip("\n") + "\n\n" + body
        else:
            text = text[: span[0]] + body + "\n" + text[span[1] :].lstrip("\n")
        CONFIG_PATH.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    _invalidate()


def create_user(name: str, password: str) -> None:
    """New user, or a reset of an existing one: new keys, so their old texts become unreadable."""
    public, private = crypto.new_keypair(password)
    _write_user(name, {"password": hash_password(password), "public_key": public, "private_key": private})


def change_password(name: str, old_password: str, new_password: str) -> bool:
    """Keeps the user's keys (and so their texts), re-encrypting the private key with the new password."""
    u = users().get(name)
    if not u or not check_password(old_password, u["password"]):
        return False
    if u["private_key"]:
        priv = crypto.unlock_private_key(u["private_key"], old_password)
        public = u["public_key"]
    else:
        public, private = crypto.new_keypair(new_password)
        priv = crypto.unlock_private_key(private, new_password)
    _write_user(
        name,
        {
            "password": hash_password(new_password),
            "public_key": public,
            "private_key": crypto.protect_private_key(priv, new_password),
        },
    )
    return True


def delete_user(name: str) -> bool:
    with _write_lock:
        text = CONFIG_PATH.read_text(encoding="utf-8")
        span = _section_span(text, name)
        if span is None:
            return False
        text = text[: span[0]].rstrip("\n") + "\n\n" + text[span[1] :].lstrip("\n")
        CONFIG_PATH.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    _invalidate()
    return True
