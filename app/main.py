"""StoryRAM Story web app with Google sign-in.

Run from the project root with the project venv:
    .venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Auth flow (Google Identity Services):
    1. GET /api/auth/config       -> the Google OAuth Client ID (or "")
    2. Browser shows the Google button and returns an ID token (JWT)
    3. POST /api/auth/google      -> verifies the token against Google's JWKS,
       upserts the user in app/storyram.db (SQLite), issues a 30-day session
    4. /api/generate requires Authorization: Bearer <session-token>

Setup: save your OAuth Client ID in app/google_client_id.txt (see AUTH_SETUP.md).
"""
import datetime as dt
import hashlib
import os
import re
import secrets
import sqlite3
import time
from pathlib import Path

import jwt
import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from jwt import PyJWKClient
from pydantic import BaseModel, Field

from model import Config, MiniGPT
from sft_utils import build_free_prompt
from tokenizer_utils import load_tokenizer

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / 'checkpoints' / 'general_v2.pt'
TOKENIZER = ROOT / 'tokenizer_real.json'
AUTH_DB = ROOT / 'app' / 'storyram.db'
CLIENT_ID_FILE = ROOT / 'app' / 'google_client_id.txt'
SESSION_DAYS = 30
JWKS_URL = 'https://www.googleapis.com/oauth2/v3/certs'
VALID_ISSUERS = ('accounts.google.com', 'https://accounts.google.com')


def google_client_id() -> str:
    env = os.environ.get('GOOGLE_CLIENT_ID', '').strip()
    if env:
        return env
    if CLIENT_ID_FILE.exists():
        return CLIENT_ID_FILE.read_text(encoding='utf-8').strip()
    return ''


CLIENT_ID = google_client_id()
_jwk_client = None


def get_jwk_client() -> PyJWKClient:
    global _jwk_client
    if _jwk_client is None:
        _jwk_client = PyJWKClient(JWKS_URL)
    return _jwk_client


def db() -> sqlite3.Connection:
    con = sqlite3.connect(AUTH_DB)
    con.row_factory = sqlite3.Row
    return con


def init_auth_db() -> None:
    with db() as con:
        con.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            google_sub TEXT UNIQUE NOT NULL,
            email TEXT, name TEXT, picture TEXT,
            created_at TEXT NOT NULL)''')
        con.execute('''CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            expires_at TEXT NOT NULL)''')
        con.execute('''CREATE TABLE IF NOT EXISTS password_resets (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            expires_at TEXT NOT NULL,
            used INTEGER NOT NULL DEFAULT 0)''')
        cols = {r[1] for r in con.execute('PRAGMA table_info(users)').fetchall()}
        if 'password_hash' not in cols:
            con.execute('ALTER TABLE users ADD COLUMN password_hash TEXT')


init_auth_db()

EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')
PBKDF2_ROUNDS = 200_000


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, PBKDF2_ROUNDS)
    return f'pbkdf2_sha256${salt.hex()}${digest.hex()}'


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, hash_hex = stored.split('$')
        if scheme != 'pbkdf2_sha256':
            return False
        digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'),
                                     bytes.fromhex(salt_hex), PBKDF2_ROUNDS)
        return secrets.compare_digest(digest.hex(), hash_hex)
    except (ValueError, AttributeError):
        return False

checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
model = MiniGPT(Config(**checkpoint['config']))
model.load_state_dict(checkpoint['model'])
model.eval()
STEP = checkpoint.get('step', 0)
TOKENS_SEEN = checkpoint.get('tokens_seen', 0)

tokenizer = load_tokenizer(str(TOKENIZER))
EOS = tokenizer.token_to_id('[EOS]')
BOS = tokenizer.token_to_id('[BOS]')

app = FastAPI(title='StoryRAM Story')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:8000', 'http://127.0.0.1:8000',
                   'http://localhost:5500', 'http://127.0.0.1:5500',
                   'http://localhost:3000', 'http://127.0.0.1:3000',
                   'null'],  # 'null' covers pages opened directly from disk
    allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type', 'Authorization'],
)
app.mount('/static', StaticFiles(directory=str(ROOT / 'app' / 'static')), name='static')


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    new_tokens: int = Field(default=350, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    top_k: int = Field(default=40, ge=1, le=100)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class GoogleAuthRequest(BaseModel):
    credential: str = Field(min_length=20)


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=6, max_length=200)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=1, max_length=200)


class ForgotRequest(BaseModel):
    email: str = Field(min_length=3, max_length=200)


class ResetRequest(BaseModel):
    token: str = Field(min_length=20, max_length=200)
    password: str = Field(min_length=6, max_length=200)


@app.get('/')
def index() -> FileResponse:
    return FileResponse(ROOT / 'app' / 'static' / 'landing.html')


@app.get('/chat')
def chat() -> FileResponse:
    return FileResponse(ROOT / 'app' / 'static' / 'index.html')


@app.get('/health')
@app.get('/api/health')
def health() -> dict:
    return {
        'ok': True,
        'model': CHECKPOINT.name,
        'step': STEP,
        'tokens_seen': TOKENS_SEEN,
        'parameters': checkpoint.get('parameters', 0),
        'auth_configured': bool(CLIENT_ID),
    }


@app.get('/api/auth/config')
def auth_config() -> dict:
    return {'client_id': CLIENT_ID, 'configured': bool(CLIENT_ID)}


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def create_session(user_id: int) -> tuple[str, str]:
    token = secrets.token_urlsafe(32)
    expires_at = (dt.datetime.now(dt.timezone.utc)
                  + dt.timedelta(days=SESSION_DAYS)).isoformat(timespec='seconds')
    with db() as con:
        con.execute('INSERT INTO sessions (token, user_id, expires_at) VALUES (?, ?, ?)',
                    (token, user_id, expires_at))
    return token, expires_at


def user_payload(row: sqlite3.Row) -> dict:
    return {'sub': row['google_sub'], 'email': row['email'],
            'name': row['name'], 'picture': row['picture']}


@app.post('/api/auth/register')
def auth_register(req: RegisterRequest):
    name = req.name.strip()
    email = req.email.strip().lower()
    if not name:
        raise HTTPException(400, 'Name is required.')
    if not EMAIL_RE.match(email):
        raise HTTPException(400, 'Enter a valid email address.')
    if len(req.password) < 6:
        raise HTTPException(400, 'Password must be at least 6 characters.')
    password_hash = hash_password(req.password)
    with db() as con:
        row = con.execute('SELECT * FROM users WHERE lower(email) = ?', (email,)).fetchone()
        if row is not None:
            if row['password_hash']:
                raise HTTPException(409, 'An account with this email already exists — please log in.')
            # Google-only account (no password yet): attach the password to it.
            con.execute('UPDATE users SET password_hash = ?, name = ? WHERE id = ?',
                        (password_hash, row['name'] or name, row['id']))
            user_id, is_new = row['id'], False
        else:
            cur = con.execute(
                'INSERT INTO users (google_sub, email, name, picture, created_at, password_hash) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                ('pw:' + email, email, name, '', now_iso(), password_hash))
            user_id, is_new = cur.lastrowid, True
    token, expires_at = create_session(user_id)
    with db() as con:
        user = con.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    return {'token': token, 'expires_at': expires_at, 'is_new_account': is_new,
            'user': user_payload(user)}


@app.post('/api/auth/login')
def auth_login(req: LoginRequest):
    email = req.email.strip().lower()
    with db() as con:
        user = con.execute('SELECT * FROM users WHERE lower(email) = ?', (email,)).fetchone()
    if user is None or not user['password_hash']:
        raise HTTPException(401, 'No account with this email — create one first.')
    if not verify_password(req.password, user['password_hash']):
        raise HTTPException(401, 'Incorrect password.')
    token, expires_at = create_session(user['id'])
    return {'token': token, 'expires_at': expires_at, 'is_new_account': False,
            'user': user_payload(user)}


@app.post('/api/auth/forgot-password')
def auth_forgot(req: ForgotRequest):
    """Create a one-time 15-minute reset token.

    This app has no mail server, so the token is returned to the local browser
    rather than emailed. Only the SHA-256 hash of the token is stored.
    """
    email = req.email.strip().lower()
    reset_token = None
    with db() as con:
        row = con.execute('SELECT id FROM users WHERE lower(email) = ? AND password_hash IS NOT NULL',
                          (email,)).fetchone()
        if row is not None:
            reset_token = secrets.token_urlsafe(32)
            token_hash = hashlib.sha256(reset_token.encode('utf-8')).hexdigest()
            expires_at = (dt.datetime.now(dt.timezone.utc)
                          + dt.timedelta(minutes=15)).isoformat(timespec='seconds')
            con.execute('DELETE FROM password_resets WHERE user_id = ?', (row['id'],))
            con.execute('INSERT INTO password_resets (token_hash, user_id, expires_at) VALUES (?, ?, ?)',
                        (token_hash, row['id'], expires_at))
    return {'ok': True,
            'message': 'If an account with that email has a password, a one-time reset link is ready below.',
            'reset_token': reset_token,
            'expires_in_minutes': 15}


@app.post('/api/auth/reset-password')
def auth_reset(req: ResetRequest):
    token_hash = hashlib.sha256(req.token.strip().encode('utf-8')).hexdigest()
    now = now_iso()
    with db() as con:
        row = con.execute('SELECT user_id, expires_at, used FROM password_resets WHERE token_hash = ?',
                          (token_hash,)).fetchone()
        if row is None or row['used'] or row['expires_at'] < now:
            raise HTTPException(400, 'This reset link is invalid or has expired. Request a new one.')
        password_hash = hash_password(req.password)
        con.execute('UPDATE users SET password_hash = ? WHERE id = ?', (password_hash, row['user_id']))
        con.execute('UPDATE password_resets SET used = 1 WHERE token_hash = ?', (token_hash,))
        con.execute('DELETE FROM sessions WHERE user_id = ?', (row['user_id'],))
    return {'ok': True, 'message': 'Password updated. Please log in with your new password.'}


@app.post('/api/auth/google')
def auth_google(req: GoogleAuthRequest):
    if not CLIENT_ID:
        raise HTTPException(503, 'Google sign-in is not configured on the server. '
                                 'Save the OAuth Client ID in app/google_client_id.txt (see AUTH_SETUP.md).')
    try:
        signing_key = get_jwk_client().get_signing_key_from_jwt(req.credential)
        payload = jwt.decode(req.credential, signing_key.key,
                             algorithms=['RS256'], audience=CLIENT_ID)
    except jwt.PyJWKClientError as exc:
        raise HTTPException(401, f'Could not verify the Google token: {exc}')
    except jwt.InvalidTokenError as exc:
        raise HTTPException(401, f'Invalid Google token: {exc}')
    if payload.get('iss') not in VALID_ISSUERS:
        raise HTTPException(401, 'Token was not issued by Google.')
    if not payload.get('email_verified', False):
        raise HTTPException(401, 'Google account email is not verified.')

    sub = payload['sub']
    email = payload.get('email', '')
    name = payload.get('name', '')
    picture = payload.get('picture', '')
    with db() as con:
        user = con.execute('SELECT * FROM users WHERE google_sub = ?', (sub,)).fetchone()
        if user is None:
            cur = con.execute(
                'INSERT INTO users (google_sub, email, name, picture, created_at) '
                'VALUES (?, ?, ?, ?, ?)', (sub, email, name, picture, now_iso()))
            user_id = cur.lastrowid
            is_new = True
        else:
            user_id = user['id']
            con.execute('UPDATE users SET email = ?, name = ?, picture = ? WHERE id = ?',
                        (email, name, picture, user_id))
            is_new = False
        token, expires_at = create_session(user_id)
    return {'token': token, 'expires_at': expires_at, 'is_new_account': is_new,
            'user': user_payload({'google_sub': sub, 'email': email,
                                  'name': name, 'picture': picture})}


def current_user(authorization: str | None = Header(default=None)) -> sqlite3.Row:
    if not authorization or not authorization.startswith('Bearer '):
        raise HTTPException(401, 'Sign in required.')
    token = authorization[len('Bearer '):]
    with db() as con:
        row = con.execute(
            'SELECT s.expires_at AS expires_at, u.id AS user_id, u.google_sub, '
            'u.email, u.name, u.picture FROM sessions s '
            'JOIN users u ON u.id = s.user_id WHERE s.token = ?', (token,)).fetchone()
    if row is None:
        raise HTTPException(401, 'Session not found — sign in again.')
    if row['expires_at'] < now_iso():
        raise HTTPException(401, 'Session expired — sign in again.')
    return row


@app.post('/api/auth/logout')
def auth_logout(authorization: str | None = Header(default=None)):
    if authorization and authorization.startswith('Bearer '):
        with db() as con:
            con.execute('DELETE FROM sessions WHERE token = ?', (authorization[len('Bearer '):],))
    return {'ok': True}


@app.post('/api/generate')
def generate(req: GenerateRequest, user: sqlite3.Row = Depends(current_user)):
    torch.manual_seed(req.seed or (int(time.time() * 1000) % (2**31 - 1)))
    ids = [BOS] + tokenizer.encode(build_free_prompt(req.prompt)).ids
    x = torch.tensor([ids], dtype=torch.long)
    out = model.generate(x, max_new_tokens=req.new_tokens,
                         temperature=req.temperature, top_k=req.top_k)[0].tolist()
    out = out[len(ids):]
    if EOS in out:
        out = out[:out.index(EOS)]
    text = tokenizer.decode(out, skip_special_tokens=True).strip()
    return JSONResponse({'text': text, 'tokens': len(out), 'step': STEP,
                         'model': CHECKPOINT.name,
                         'user': {'email': user['email'], 'name': user['name']}})
