"""Entry point:
python -m app                  run the server
python -m app adduser NAME     add a user or change their password
python -m app deluser NAME     remove a user
python -m app users            list users
"""

import logging
import logging.handlers
import os
import socket
import sys

from .config import CONFIG_PATH, listen_host, settings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def setup_logging() -> None:
    settings.log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    file_h = logging.handlers.RotatingFileHandler(
        settings.log_file, maxBytes=10_000_000, backupCount=5, encoding="utf-8"
    )
    file_h.setFormatter(fmt)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(settings.log_level)
    root.handlers[:] = [file_h, console]
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _adduser(argv: list[str]) -> None:
    import getpass

    from . import auth

    if len(argv) != 1 or not auth.USERNAME_RE.match(argv[0]):
        raise SystemExit("usage: adduser.bat NAME   (lowercase latin letters, digits, - and _)")
    name = argv[0]
    old = None
    if name in auth.users():
        print(f"User {name} exists. Their texts are encrypted with their password.")
        old = getpass.getpass("current password (leave empty to RESET: all their stored texts become unreadable): ")
        if old:
            if not auth.check_password(old, auth.users()[name]["password"]):
                raise SystemExit("wrong current password, nothing changed")
        elif input(f"Reset {name}: their stored texts will be lost for good. Type RESET to continue: ") != "RESET":
            raise SystemExit("cancelled, nothing changed")
    pw = getpass.getpass(f"new password for {name}: ")
    if len(pw) < 6:
        raise SystemExit("password must be at least 6 characters")
    if getpass.getpass("again: ") != pw:
        raise SystemExit("passwords don't match")
    if old:
        auth.change_password(name, old, pw)
        print(f"password changed, texts kept, signed out everywhere: {name}")
    else:
        existed = name in auth.users()
        auth.create_user(name, pw)
        print(f"{'user reset (old texts unreadable)' if existed else 'user added'}: {name}  ({CONFIG_PATH})")


def _deluser(argv: list[str]) -> None:
    from . import auth

    if len(argv) != 1:
        raise SystemExit("usage: deluser.bat NAME")
    if not auth.delete_user(argv[0]):
        raise SystemExit(f"no such user: {argv[0]}")
    print(f"user removed: {argv[0]}  (their encrypted texts can no longer be opened; files go at expiry)")


def port_taken(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as s:
        try:
            s.bind((host, port))
        except OSError:
            return True
    return False


def main() -> None:
    argv = sys.argv[1:]
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    if argv[:1] == ["adduser"]:
        return _adduser(argv[1:])
    if argv[:1] == ["deluser"]:
        return _deluser(argv[1:])
    if argv[:1] == ["users"]:
        from . import auth

        print("\n".join(auth.users()) or "no users yet: adduser.bat NAME")
        return
    if argv:
        raise SystemExit(__doc__)

    setup_logging()
    if settings.auth_enabled:
        from . import auth

        if not auth.users():
            # refuse to start rather than open everyone's recordings to the network
            logging.getLogger("localscribe").error(
                "[auth] enabled = true, but there are no users yet. Add one with:  adduser.bat NAME"
            )
            sys.exit(2)
    host = listen_host(settings)
    if port_taken(host, settings.port):
        # most likely LocalScribe is already running (autostart plus a manual start): say so before loading the model
        logging.getLogger("localscribe").error(
            "port %s is already in use: LocalScribe is probably running already (http://localhost:%s)",
            settings.port,
            settings.port,
        )
        sys.exit(3)

    import uvicorn

    from .main import app

    if host != settings.host:
        logging.getLogger("localscribe").warning(
            "sign-in is off: listening on %s only, not on the network (see lan_without_sign_in in config.toml)", host
        )
    uvicorn.run(app, host=host, port=settings.port, log_config=None, access_log=False, timeout_keep_alive=30)


if __name__ == "__main__":
    main()
