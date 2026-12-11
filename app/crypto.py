"""Per-user encryption of stored transcripts.

Every user has an X25519 key pair. The private key is stored in config.toml encrypted with a key
derived from the user's password (scrypt + AES-256-GCM), so nobody without the password can open it,
including whoever administers this computer. Results are sealed to the user's public key, so the
server can encrypt without the password but cannot decrypt without it.

At sign-in the password unlocks the private key; it then travels only in the user's own cookie,
wrapped with the server key (data/secret.key), and is never written to disk in the clear.
"""

import base64
import hashlib
import os

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MAGIC = b"LS1"
_RAW = serialization.Encoding.Raw


class DecryptError(Exception):
    pass


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _kek(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024 * 1024, dklen=32)


def _priv_raw(k: X25519PrivateKey) -> bytes:
    return k.private_bytes(_RAW, serialization.PrivateFormat.Raw, serialization.NoEncryption())


def _pub_raw(k: X25519PublicKey) -> bytes:
    return k.public_bytes(_RAW, serialization.PublicFormat.Raw)


# ---------- user key pair ----------


def protect_private_key(priv: bytes, password: str) -> str:
    salt, nonce = os.urandom(16), os.urandom(12)
    ct = AESGCM(_kek(password, salt)).encrypt(nonce, priv, b"localscribe-private-key")
    return "v1$" + "$".join(_b64(x) for x in (salt, nonce, ct))


def unlock_private_key(stored: str, password: str) -> bytes:
    try:
        _, salt, nonce, ct = stored.split("$")
        return AESGCM(_kek(password, _unb64(salt))).decrypt(_unb64(nonce), _unb64(ct), b"localscribe-private-key")
    except Exception as e:  # noqa: BLE001
        raise DecryptError("wrong password or damaged key") from e


def new_keypair(password: str) -> tuple[str, str]:
    """-> (public_key, protected_private_key) as stored in config.toml"""
    k = X25519PrivateKey.generate()
    return _b64(_pub_raw(k.public_key())), protect_private_key(_priv_raw(k), password)


# ---------- sealing data to a user ----------


def _box_key(shared: bytes, eph_pub: bytes, rcpt_pub: bytes) -> bytes:
    return HKDF(hashes.SHA256(), 32, salt=None, info=b"localscribe-v1" + eph_pub + rcpt_pub).derive(shared)


def seal(public_key: str, data: bytes) -> bytes:
    rcpt_pub = _unb64(public_key)
    eph = X25519PrivateKey.generate()
    eph_pub = _pub_raw(eph.public_key())
    key = _box_key(eph.exchange(X25519PublicKey.from_public_bytes(rcpt_pub)), eph_pub, rcpt_pub)
    nonce = os.urandom(12)
    return MAGIC + eph_pub + nonce + AESGCM(key).encrypt(nonce, data, None)


def open_sealed(priv: bytes, blob: bytes) -> bytes:
    try:
        if not blob.startswith(MAGIC):
            raise ValueError("not a LocalScribe sealed blob")
        eph_pub, nonce, ct = blob[3:35], blob[35:47], blob[47:]
        k = X25519PrivateKey.from_private_bytes(priv)
        key = _box_key(k.exchange(X25519PublicKey.from_public_bytes(eph_pub)), eph_pub, _pub_raw(k.public_key()))
        return AESGCM(key).decrypt(nonce, ct, None)
    except Exception as e:  # noqa: BLE001
        raise DecryptError("cannot decrypt with this key") from e


def seal_text(public_key: str, text: str) -> str:
    return "enc:" + _b64(seal(public_key, text.encode("utf-8")))


def open_text(priv: bytes | None, stored: str) -> str:
    if not stored.startswith("enc:"):
        return stored
    if priv is None:
        raise DecryptError("no key")
    return open_sealed(priv, _unb64(stored[4:])).decode("utf-8")


# ---------- carrying the unlocked key in the user's cookie ----------


def _cookie_key(server_secret: bytes) -> bytes:
    return HKDF(hashes.SHA256(), 32, salt=None, info=b"localscribe-cookie-key").derive(server_secret)


def wrap_for_cookie(priv: bytes, server_secret: bytes, bind: str) -> str:
    nonce = os.urandom(12)
    return _b64(nonce + AESGCM(_cookie_key(server_secret)).encrypt(nonce, priv, bind.encode()))


def unwrap_from_cookie(value: str, server_secret: bytes, bind: str) -> bytes | None:
    try:
        raw = _unb64(value)
        return AESGCM(_cookie_key(server_secret)).decrypt(raw[:12], raw[12:], bind.encode())
    except Exception:  # noqa: BLE001
        return None
