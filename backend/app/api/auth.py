"""Demo login: fixed rep accounts and an HMAC-signed bearer token (no IAP in the demo).

Production would put the service behind Identity-Aware Proxy instead.
"""

from __future__ import annotations

import hashlib
import hmac
import time

from fastapi import Depends, HTTPException, Query, Request

from app.config import get_settings

REPS = {"rep1": "Avery (Tier 1)", "rep2": "Blake (Tier 2)", "demo": "Demo Rep"}
TOKEN_TTL_S = 12 * 3600


def _sign(payload: str) -> str:
    key = get_settings().auth_secret.encode()
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()[:32]


def issue_token(rep_id: str) -> str:
    exp = int(time.time()) + TOKEN_TTL_S
    payload = f"{rep_id}.{exp}"
    return f"{payload}.{_sign(payload)}"


def verify_token(token: str) -> str | None:
    try:
        rep_id, exp, sig = token.rsplit(".", 2)
    except ValueError:
        return None
    if not hmac.compare_digest(sig, _sign(f"{rep_id}.{exp}")) or int(exp) < time.time():
        return None
    return rep_id if rep_id in REPS else None


def current_rep(request: Request, token: str | None = Query(default=None)) -> str:
    """Bearer header, or ?token= for EventSource (which cannot set headers)."""
    auth = request.headers.get("authorization", "")
    raw = auth[7:] if auth.lower().startswith("bearer ") else token
    rep = verify_token(raw) if raw else None
    if not rep:
        raise HTTPException(401, "login required")
    return rep


Rep = Depends(current_rep)
