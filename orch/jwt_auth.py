from __future__ import annotations

import base64
import hashlib
import hmac
import importlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_JWKS_ALLOWED_ALGS = ("RS256", "ES256", "EdDSA")
_JWKS_CLIENTS: dict[str, Any] = {}
_JWKS_LOCK = threading.Lock()


def _is_allowed_jwks_url(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme == "https" and parsed.hostname:
        return True
    return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}


def resolve_jwks_url() -> str | None:
    url = os.getenv("ORCH_COORDINATION_JWKS_URL", "").strip()
    if not url:
        return None
    if not _is_allowed_jwks_url(url):
        raise ValueError("ORCH_COORDINATION_JWKS_URL must use https:// (or http:// on localhost)")
    return url


def verify_jwks_jwt(
    token: str,
    jwks_url: str,
    *,
    issuer: str | None = None,
    audience: str | None = None,
    jwks_client: Any | None = None,
    jwt_module: Any | None = None,
) -> dict[str, Any] | None:
    """Verify an asymmetric RS256/ES256/EdDSA JWT against an OIDC JWKS endpoint (requires optional `orch-ai[oidc]`)."""
    if not token or token.count(".") != 2 or not _is_allowed_jwks_url(jwks_url):
        return None
    try:
        mod = jwt_module if jwt_module is not None else importlib.import_module("jwt")
    except ImportError:
        return None
    try:
        header = mod.get_unverified_header(token)
    except Exception:
        return None
    if not isinstance(header, dict) or header.get("alg") not in _JWKS_ALLOWED_ALGS:
        return None
    try:
        if jwks_client is None:
            with _JWKS_LOCK:
                jwks_client = _JWKS_CLIENTS.get(jwks_url)
                if jwks_client is None:
                    jwks_client = mod.PyJWKClient(jwks_url, cache_keys=True, lifespan=300)
                    _JWKS_CLIENTS[jwks_url] = jwks_client
        signing_key = jwks_client.get_signing_key_from_jwt(token)
        decode_kwargs: dict[str, Any] = {
            "algorithms": list(_JWKS_ALLOWED_ALGS),
            "options": {"require": ["exp"]},
        }
        if issuer is not None:
            decode_kwargs["issuer"] = issuer
        if audience is not None:
            decode_kwargs["audience"] = audience
        else:
            decode_kwargs["options"]["verify_aud"] = False
        claims = mod.decode(token, signing_key.key, **decode_kwargs)
        return claims if isinstance(claims, dict) else None
    except Exception:
        return None


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padded = segment + "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def sign_hs256_jwt(payload: dict[str, Any], secret: str) -> str:
    """Create a compact HS256 JWT for testing or local token issuance."""
    if len(secret) < 32:
        raise ValueError("JWT secret must contain at least 32 characters")
    header = {"alg": "HS256", "typ": "JWT"}
    h_seg = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    p_seg = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{h_seg}.{p_seg}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_seg}.{p_seg}.{_b64url_encode(sig)}"


def verify_hs256_jwt(
    token: str,
    secret: str,
    *,
    issuer: str | None = None,
    audience: str | None = None,
    now: float | None = None,
    leeway_seconds: float = 10.0,
) -> dict[str, Any] | None:
    """Verify an HS256 JWT in constant time. Rejects unsigned/non-HS256, expired, or tampered tokens."""
    if not token or len(secret) < 32:
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    h_seg, p_seg, s_seg = parts
    try:
        header = json.loads(_b64url_decode(h_seg))
        payload = json.loads(_b64url_decode(p_seg))
        provided_sig = _b64url_decode(s_seg)
    except Exception:
        return None
    if not isinstance(header, dict) or not isinstance(payload, dict):
        return None
    if header.get("alg") != "HS256":
        return None
    typ = header.get("typ")
    if typ is not None and str(typ).upper() != "JWT":
        return None

    signing_input = f"{h_seg}.{p_seg}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None

    current = time.time() if now is None else now
    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None  # Require explicit expiration on federated JWTs.
    if current > float(exp) + leeway_seconds:
        return None

    nbf = payload.get("nbf")
    if nbf is not None:
        if isinstance(nbf, bool) or not isinstance(nbf, (int, float)):
            return None
        if current + leeway_seconds < float(nbf):
            return None

    if issuer is not None and payload.get("iss") != issuer:
        return None
    if audience is not None:
        aud = payload.get("aud")
        if isinstance(aud, str):
            if aud != audience:
                return None
        elif isinstance(aud, list):
            if audience not in aud:
                return None
        else:
            return None

    return payload


def resolve_jwt_secret() -> str | None:
    """Resolve optional HS256 JWT signing secret from environment or secret file."""
    direct = os.getenv("ORCH_COORDINATION_JWT_SECRET", "").strip()
    file_path = os.getenv("ORCH_COORDINATION_JWT_SECRET_FILE", "").strip()
    if direct and file_path:
        raise ValueError("Set only one of ORCH_COORDINATION_JWT_SECRET or ORCH_COORDINATION_JWT_SECRET_FILE")
    secret = ""
    if file_path:
        try:
            secret = Path(file_path).expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"cannot read JWT secret file '{file_path}': {exc}") from exc
    elif direct:
        secret = direct
    if not secret:
        return None
    if len(secret) < 32:
        raise ValueError("ORCH_COORDINATION_JWT_SECRET must contain at least 32 characters")
    return secret
