"""
Wren email sign-in with a 6-digit code (no passwords)
=====================================================
A second way to sign in next to Google. It ends the same way Google does:
the app receives {email, token}, where token is the signed proof from
auth.make_token(), so chats / premium / restore work unchanged.

Flow:
    1. POST /auth/email/request {email}
       We email a 6-digit code to that address.
    2. POST /auth/email/verify {email, code}
       Right code -> {email, token}. That is the proof the person can read
       that inbox, which is exactly what "signed in as this email" means.

There is no password and no account table: nothing to leak, reset or
brute-force offline. Typing someone else's address only makes THEM receive
an email; without their inbox you can't get past step 2.

Protections:
  * strict address check (ASCII only, no commas / brackets / quotes / control
    characters, bounded lengths) before anything touches the DB or the mailer
  * codes are stored as HMACs (never plaintext), single use, expire in 10 min
  * 5 wrong guesses kill the code, and at most 10 wrong guesses per address
    per hour in total, so asking for fresh codes can't be used to keep guessing
  * limits are kept per INBOX, not per spelling: Gmail ignores dots and
    "+tags", so a.b@gmail.com / ab+1@gmail.com share one limit
  * one code email per inbox per 60 s, at most 5 per hour, a global hourly
    cap, and an optional per-IP cap. The counters live in the same row as the
    code but are NOT deleted when the code expires or is used, so the hourly
    limits really last an hour
  * the reply to /request is identical no matter what, and a failed mail
    send removes the pending code so the user can just retry
  * the Google Play review account can never be signed into by emailed code
    (it has its own password route), so owning that mailbox gains nothing

Env vars (Render dashboard):
    RESEND_API_KEY   API key from resend.com (sends over HTTPS - Render's
                     free tier blocks SMTP ports)
    MAIL_FROM        e.g. "Wren AI <noreply@yourdomain.com>". The domain
                     must be verified with Resend, otherwise it can only
                     deliver to your own address.
    EMAIL_AUTH       default on. "0" turns email sign-in off entirely.
    EMAIL_MAX_PER_HOUR  rough global cap on code emails per hour (default 300)
    EMAIL_MAX_PER_IP_HOUR  code requests per IP per hour (default 30; many
                     phones share one IP on mobile networks, so keep it loose)

Wiring the per-IP cap (optional): where the route calls email_request, pass
the caller's address, e.g.  email_request(payload, rid, ip=request.client.host)
Behind Cloudflare use the CF-Connecting-IP header instead. If you pass nothing
the per-IP check is simply skipped.
"""

import os
import re
import time
import hmac
import hashlib
import logging
import secrets
import datetime as dt

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field

import auth

log = logging.getLogger("wren-backend")

RESEND_API_KEY = os.environ.get("RESEND_API_KEY", "").strip()
MAIL_FROM = os.environ.get("MAIL_FROM", "").strip()
EMAIL_AUTH_ENABLED = os.environ.get("EMAIL_AUTH", "1") != "0"


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


MAX_EMAILS_PER_HOUR = _int_env("EMAIL_MAX_PER_HOUR", 300)
MAX_REQUESTS_PER_IP_PER_HOUR = _int_env("EMAIL_MAX_PER_IP_HOUR", 30)

CODE_TTL_SECONDS = 10 * 60
CODE_MAX_ATTEMPTS = 5
MAX_WRONG_GUESSES_PER_HOUR = 10
RESEND_COOLDOWN_SECONDS = 60
MAX_CODES_PER_EMAIL_PER_HOUR = 5
_HOUR = dt.timedelta(hours=1)

# Addresses that must never sign in by emailed code. The Play review account
# has its own password route (auth_review.py); if anyone ever controlled that
# mailbox they could otherwise get a Pro token from here.
BLOCKED_EMAILS = {"pro_email@wren.ai"}

_EMAIL_MAX_LEN = 254
_EMAIL_LOCAL_MAX = 64
_EMAIL_RE = re.compile(
    r"^[a-z0-9_](?:[a-z0-9._+-]*[a-z0-9_])?"
    r"@(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}$",
    re.ASCII)

_OK_MSG = "A 6-digit code is on its way to your email."


class EmailRequest(BaseModel):
    # max_length keeps oversized bodies from being parsed and hashed at all
    email: str = Field(..., max_length=320)


class EmailVerifyRequest(BaseModel):
    email: str = Field(..., max_length=320)
    code: str = Field(..., max_length=16)


class EmailOkResponse(BaseModel):
    ok: bool = True
    message: str = ""
    # Seconds the app should wait before offering "Resend code".
    retry_after: int = RESEND_COOLDOWN_SECONDS


class EmailTokenResponse(BaseModel):
    email: str
    token: str


def _err(status: int, msg: str, rid: str):
    return HTTPException(status_code=status, detail={"error": msg, "request_id": rid})


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _check_email(email, rid: str) -> str:
    e = email.strip().lower() if isinstance(email, str) else ""
    ok = (e.isascii()
          and len(e) <= _EMAIL_MAX_LEN
          and e.count("@") == 1
          and len(e.partition("@")[0]) <= _EMAIL_LOCAL_MAX
          and ".." not in e
          and _EMAIL_RE.match(e) is not None)
    if not ok:
        raise _err(400, "enter a valid email address", rid)
    return e


def _inbox_key(email: str) -> str:
    """One key per real inbox. Gmail ignores dots and +tags in the name part
    (and googlemail.com is the same service), so all those spellings share
    one rate limit and one pending code. This key is only used inside this
    file; the token still carries the address as the person typed it."""
    local, _, domain = email.partition("@")
    if domain in ("gmail.com", "googlemail.com"):
        local = local.split("+", 1)[0].replace(".", "")
        domain = "gmail.com"
    return f"{local}@{domain}"


def _is_blocked(email: str) -> bool:
    return email in BLOCKED_EMAILS or _inbox_key(email) in BLOCKED_EMAILS


def _code_hash(key: str, code: str) -> str:
    return hmac.new(auth.AUTH_TOKEN_SECRET.encode("utf-8"),
                    f"wren-email-otp-v1|{key}|{code}".encode("utf-8"),
                    hashlib.sha256).hexdigest()


# Per-IP request counter. In memory on purpose: it only has to slow a script
# down, and it resets on restart, which is fine for that job.
_ip_hits: dict = {}


def _check_ip(ip: str, rid: str):
    if not ip or MAX_REQUESTS_PER_IP_PER_HOUR <= 0:
        return
    t = time.monotonic()
    hits = [x for x in _ip_hits.get(ip, ()) if t - x < 3600]
    if len(hits) >= MAX_REQUESTS_PER_IP_PER_HOUR:
        _ip_hits[ip] = hits
        log.warning(f"[{rid}] /auth/email/request: per-IP cap hit")
        raise _err(429, "too many requests from this network, try again later", rid)
    hits.append(t)
    _ip_hits[ip] = hits
    if len(_ip_hits) > 5000:   # keep memory bounded
        for k in [k for k, v in _ip_hits.items() if not v or t - v[-1] >= 3600]:
            _ip_hits.pop(k, None)


def _require_ready(rid: str):
    if not EMAIL_AUTH_ENABLED:
        raise _err(404, "email sign-in is turned off", rid)
    if auth._pool is None:
        log.error(f"[{rid}] /auth/email: DB pool not initialized")
        raise _err(500, "server missing DATABASE_URL", rid)
    if not auth.AUTH_TOKEN_SECRET:
        log.error(f"[{rid}] /auth/email: no token secret configured")
        raise _err(500, "server not configured for sign-in", rid)


def _require_mail(rid: str):
    if not RESEND_API_KEY or not MAIL_FROM:
        log.error(f"[{rid}] /auth/email: RESEND_API_KEY / MAIL_FROM not set - "
                  "cannot send sign-in codes")
        raise _err(503, "email sign-in isn't available right now - use Google instead", rid)


async def init_tables():
    if auth._pool is None:
        return
    async with auth._pool.acquire() as conn:
        # "email" holds the inbox key (see _inbox_key), not the raw spelling.
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS auth_email_otps ("
            "email TEXT PRIMARY KEY, "
            "code_hash TEXT NOT NULL, "
            "attempts INTEGER NOT NULL DEFAULT 0, "
            "window_start TIMESTAMPTZ NOT NULL, "
            "sent_count INTEGER NOT NULL DEFAULT 1, "
            "last_sent_at TIMESTAMPTZ NOT NULL, "
            "expires_at TIMESTAMPTZ NOT NULL)")
        # Wrong guesses in the current hour, kept across fresh codes.
        await conn.execute(
            "ALTER TABLE auth_email_otps "
            "ADD COLUMN IF NOT EXISTS window_fails INTEGER NOT NULL DEFAULT 0")
    if not RESEND_API_KEY or not MAIL_FROM:
        log.warning("[auth-email] RESEND_API_KEY/MAIL_FROM not set - email "
                    "sign-in will answer 503 until they are")
    log.info("[auth-email] table ensured")


async def _send_mail(to: str, subject: str, text: str, rid: str):
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {RESEND_API_KEY}"},
                json={"from": MAIL_FROM, "to": [to], "subject": subject, "text": text})
    except httpx.RequestError as e:
        log.error(f"[{rid}] /auth/email: mail request failed: {e!r}")
        raise _err(502, "couldn't send the email - try again in a moment", rid)
    if resp.status_code >= 300:
        # Never log the message body: it contains the code.
        log.error(f"[{rid}] /auth/email: mail provider said {resp.status_code}: "
                  f"{resp.text[:200]}")
        raise _err(502, "couldn't send the email - try again in a moment", rid)


async def email_request(payload, rid: str, ip: str = "") -> EmailOkResponse:
    """Step 1: email a fresh code. Inside the resend cooldown / hourly cap the
    call still answers ok (without sending again), so the reply never depends
    on what is or isn't pending for an address."""
    _require_ready(rid)
    email = _check_email(payload.email, rid)
    _require_mail(rid)
    _check_ip(ip, rid)
    if _is_blocked(email):
        # Same reply as a real send, nothing is sent or stored.
        return EmailOkResponse(message=_OK_MSG)
    key = _inbox_key(email)

    now = _now()
    code = f"{secrets.randbelow(10 ** 6):06d}"
    async with auth._pool.acquire() as conn:
        async with conn.transaction():
            # Only rows older than an hour are dropped. Expired or used codes
            # stay (harmlessly) so the per-hour counters survive.
            await conn.execute(
                "DELETE FROM auth_email_otps WHERE last_sent_at < $1", now - _HOUR)
            recent = await conn.fetchval(
                "SELECT COALESCE(SUM(sent_count), 0) FROM auth_email_otps "
                "WHERE last_sent_at > $1", now - _HOUR)
            if recent is not None and recent >= MAX_EMAILS_PER_HOUR:
                log.warning(f"[{rid}] /auth/email/request: global hourly email cap reached")
                raise _err(429, "too many sign-ins right now, try again later", rid)

            row = await conn.fetchrow(
                "SELECT window_start, sent_count, last_sent_at, window_fails "
                "FROM auth_email_otps WHERE email = $1 FOR UPDATE", key)
            window_start, sent_count, window_fails = now, 1, 0
            if row:
                if (now - row["last_sent_at"]).total_seconds() < RESEND_COOLDOWN_SECONDS:
                    return EmailOkResponse(message=_OK_MSG)
                if (now - row["window_start"]) < _HOUR:
                    if row["sent_count"] >= MAX_CODES_PER_EMAIL_PER_HOUR:
                        log.info(f"[{rid}] /auth/email/request: hourly per-address cap hit")
                        return EmailOkResponse(message=_OK_MSG)
                    window_start = row["window_start"]
                    sent_count = row["sent_count"] + 1
                    window_fails = row["window_fails"]
            await conn.execute(
                "INSERT INTO auth_email_otps (email, code_hash, attempts, window_start, "
                "sent_count, last_sent_at, expires_at, window_fails) "
                "VALUES ($1, $2, 0, $3, $4, $5, $6, $7) "
                "ON CONFLICT (email) DO UPDATE SET "
                "code_hash = EXCLUDED.code_hash, attempts = 0, "
                "window_start = EXCLUDED.window_start, sent_count = EXCLUDED.sent_count, "
                "last_sent_at = EXCLUDED.last_sent_at, expires_at = EXCLUDED.expires_at, "
                "window_fails = EXCLUDED.window_fails",
                key, _code_hash(key, code), window_start, sent_count, now,
                now + dt.timedelta(seconds=CODE_TTL_SECONDS), window_fails)

    try:
        await _send_mail(
            email, f"Your Wren AI sign-in code: {code}",
            f"Your Wren AI sign-in code is {code}\n\n"
            f"Enter it in the app to sign in. It expires in "
            f"{CODE_TTL_SECONDS // 60} minutes.\n\n"
            "If you didn't ask for this, ignore this email - nobody can sign in "
            "as you without the code.", rid)
    except HTTPException:
        # Nothing was delivered, so don't leave a pending row behind that
        # would silence retries for the whole resend cooldown.
        async with auth._pool.acquire() as conn:
            await conn.execute("DELETE FROM auth_email_otps WHERE email = $1", key)
        raise
    log.info(f"[{rid}] /auth/email/request: code sent")
    return EmailOkResponse(message=_OK_MSG)


async def email_verify(payload, rid: str) -> EmailTokenResponse:
    """Step 2: right code -> signed token for that email. Single use."""
    _require_ready(rid)
    email = _check_email(payload.email, rid)
    bad = _err(400, "that code is wrong or has expired", rid)
    typed = payload.code.strip() if isinstance(payload.code, str) else ""
    if len(typed) != 6 or not typed.isascii() or not typed.isdigit():
        raise bad
    if _is_blocked(email):
        raise bad
    key = _inbox_key(email)
    now = _now()
    dead = now - dt.timedelta(seconds=1)   # an "already expired" timestamp

    # Decide inside the transaction, raise after it: an exception raised
    # inside would roll back the wrong-guess counters we just wrote.
    good = False
    async with auth._pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                "SELECT code_hash, attempts, expires_at, window_start, window_fails "
                "FROM auth_email_otps WHERE email = $1 FOR UPDATE", key)
            if row and row["expires_at"] >= now:
                fails = row["window_fails"] if (now - row["window_start"]) < _HOUR else 0
                if row["attempts"] >= CODE_MAX_ATTEMPTS or fails >= MAX_WRONG_GUESSES_PER_HOUR:
                    await conn.execute(
                        "UPDATE auth_email_otps SET expires_at = $2 WHERE email = $1",
                        key, dead)
                elif not hmac.compare_digest(_code_hash(key, typed).encode(),
                                             row["code_hash"].encode()):
                    n = await conn.fetchval(
                        "UPDATE auth_email_otps SET attempts = attempts + 1, "
                        "window_fails = window_fails + 1 "
                        "WHERE email = $1 RETURNING attempts", key)
                    log.warning(f"[{rid}] /auth/email/verify: wrong code (attempt {n})")
                    if n is not None and n >= CODE_MAX_ATTEMPTS:
                        await conn.execute(
                            "UPDATE auth_email_otps SET expires_at = $2 WHERE email = $1",
                            key, dead)
                else:
                    # Right code. Burn it in the same statement that checks it,
                    # so a second request with the same code finds nothing. The
                    # row stays so the hourly counters keep counting.
                    used = await conn.fetchrow(
                        "UPDATE auth_email_otps SET code_hash = '', expires_at = $3 "
                        "WHERE email = $1 AND code_hash = $2 RETURNING email",
                        key, row["code_hash"], dead)
                    good = used is not None
    if not good:
        raise bad

    tok = auth.make_token(email)
    if not tok:
        raise _err(500, "server not configured for sign-in", rid)
    log.info(f"[{rid}] /auth/email/verify: signed in")
    return EmailTokenResponse(email=email, token=tok)
