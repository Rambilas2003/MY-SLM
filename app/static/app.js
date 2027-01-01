/* StoryRAM Chat — ChatGPT-style frontend.
   Backend: Python FastAPI (app/main.py). Each prompt generates one story. */

const API_BASE = location.origin.startsWith('http') ? location.origin : 'http://127.0.0.1:8000';
const STORE_KEY = 'minillm_chats_v1';
const AUTH_KEY = 'storyram_session';

const $ = (id) => document.getElementById(id);
const els = {
  messages: $('messages'), welcome: $('welcome'), prompt: $('prompt'), send: $('send'),
  status: $('status'), history: $('history'), modelInfo: $('modelInfo'), topModel: $('topModel'),
  tokens: $('tokens'), temp: $('temp'), tokLabel: $('tokLabel'), tempLabel: $('tempLabel'),
  sidebar: $('sidebar'), scrim: $('scrim'),
};

let chats = loadChats();
let activeId = null;
let busy = false;

/* ---------------- auth (Google sign-in) ---------------- */
function getSession() {
  try { return JSON.parse(localStorage.getItem(AUTH_KEY)); } catch { return null; }
}

function authHeaders() {
  const s = getSession();
  return s && s.token ? { Authorization: 'Bearer ' + s.token } : {};
}

async function initAuth() {
  const params = new URLSearchParams(location.search);
  const linkToken = params.get('reset');
  if (linkToken) {
    resetToken = linkToken;
    showLogin();
    setAuthMode('reset');
    return;
  }
  const session = getSession();
  if (session && session.token) {
    showApp(session.user);
    return;
  }
  showLogin();
  let cfg;
  try {
    cfg = await (await fetch(`${API_BASE}/api/auth/config`)).json();
  } catch {
    $('authNote').textContent = 'Backend offline — start the server (run_app.bat) and reload.';
    return;
  }
  googleConfigured = !!cfg.client_id;
  if (!cfg.client_id) {
    $('googleBtn').style.display = 'none';
    $('authDivider').style.display = 'none';
    const note = $('authNote');
    note.textContent = 'Google sign-in is not configured (optional). Use email and password below — see AUTH_SETUP.md to enable Google.';
    note.classList.add('info');
    return;
  }
  try {
    await loadGisScript();
    google.accounts.id.initialize({
      client_id: cfg.client_id,
      callback: handleGoogleCredential,
    });
    google.accounts.id.renderButton($('googleBtn'), {
      theme: 'filled_blue', size: 'large', width: 320, text: 'signin_with',
    });
  } catch (e) {
    $('authNote').textContent = 'Could not load Google Sign-In (no internet?). ' + e.message;
  }
}

function loadGisScript() {
  return new Promise((resolve, reject) => {
    if (window.google && window.google.accounts && window.google.accounts.id) return resolve();
    const s = document.createElement('script');
    s.src = 'https://accounts.google.com/gsi/client';
    s.async = true;
    s.defer = true;
    s.onload = resolve;
    s.onerror = () => reject(new Error('script failed to load'));
    document.head.appendChild(s);
  });
}

async function handleGoogleCredential(resp) {
  try {
    const r = await fetch(`${API_BASE}/api/auth/google`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ credential: resp.credential }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
    finishAuth(data, data.is_new_account
      ? 'Account created — welcome to StoryRAM!'
      : 'Signed in — welcome back!');
  } catch (e) {
    $('authNote').textContent = 'Sign-in failed: ' + e.message;
  }
}

function finishAuth(data, message) {
  localStorage.setItem(AUTH_KEY, JSON.stringify(data));
  showApp(data.user);
  els.status.textContent = message;
}

/* ---- traditional email/password auth ---- */
const EMAIL_RE = /^\S+@\S+\.\S+$/;
let authMode = 'register';
let resetToken = '';
let lastEmail = '';
let googleConfigured = false;

function setAuthMode(mode) {
  authMode = mode;
  const isRegister = mode === 'register';
  const isReset = mode === 'reset';
  const isForgot = mode === 'forgot';
  $('regName').style.display = isRegister ? '' : 'none';
  $('authEmail').style.display = (isRegister || mode === 'login' || isForgot) ? '' : 'none';
  $('authPassword').style.display = (isRegister || mode === 'login' || isReset) ? '' : 'none';
  $('regConfirm').style.display = (isRegister || isReset) ? '' : 'none';
  $('googleBtn').style.display = (isRegister || mode === 'login') && googleConfigured ? '' : 'none';
  $('authDivider').style.display = (isRegister || mode === 'login') && googleConfigured ? '' : 'none';
  $('forgotLink').style.display = mode === 'login' ? '' : 'none';
  if (!isForgot) $('resetLinkBox').style.display = 'none';
  $('authTitle').textContent = isRegister ? 'Create your account'
    : isForgot ? 'Reset your password'
    : isReset ? 'Set a new password' : 'Welcome back';
  $('authSub').textContent = isRegister
    ? 'Use your Google account, or sign up with your name, email and a password.'
    : isForgot ? 'Enter your account email to generate a one-time reset link.'
    : isReset ? 'Choose a new password for your account.'
    : 'Log in with your email and password, or use Google.';
  $('authSubmit').textContent = isRegister ? 'Create account'
    : isForgot ? 'Generate reset link'
    : isReset ? 'Reset password' : 'Log in';
  $('authToggle').textContent = (isRegister || isForgot || isReset)
    ? 'Already have an account? Log in'
    : 'New here? Create an account';
  $('authPassword').placeholder = isReset ? 'New password (min 6 characters)'
    : isRegister ? 'Password (min 6 characters)' : 'Password';
  $('authPassword').autocomplete = (isRegister || isReset) ? 'new-password' : 'current-password';
  $('authNote').textContent = '';
  $('authNote').classList.remove('info');
}

$('authToggle').addEventListener('click', () => setAuthMode('login'));

$('forgotLink').addEventListener('click', () => {
  $('authEmail').value = lastEmail;
  setAuthMode('forgot');
});

$('copyResetLink').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText($('resetLink').href);
    $('authNote').textContent = 'Reset link copied.';
    $('authNote').classList.add('info');
  } catch {
    $('authNote').textContent = 'Select and copy the link above.';
    $('authNote').classList.add('info');
  }
});

$('useResetLink').addEventListener('click', () => {
  setAuthMode('reset');
  $('authPassword').focus();
});

$('authForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const note = $('authNote');
  note.classList.remove('info');
  const name = $('regName').value.trim();
  const email = $('authEmail').value.trim();
  const password = $('authPassword').value;
  const confirm = $('regConfirm').value;
  lastEmail = email;

  if (authMode !== 'reset' && !EMAIL_RE.test(email)) {
    note.textContent = 'Enter a valid email address.';
    return;
  }
  if (authMode !== 'forgot') {
    if (password.length < 6) { note.textContent = 'Password must be at least 6 characters.'; return; }
    if ((authMode === 'register' || authMode === 'reset') && password !== confirm) {
      note.textContent = 'Passwords do not match.';
      return;
    }
  }
  if (authMode === 'register' && !name) { note.textContent = 'Please enter your name.'; return; }

  const btn = $('authSubmit');
  btn.disabled = true;
  try {
    if (authMode === 'forgot') {
      const r = await fetch(`${API_BASE}/api/auth/forgot-password`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email }),
      });
      const data = await r.json();
      if (!r.ok) { note.textContent = data.detail || `Error ${r.status}`; return; }
      note.textContent = data.message || 'Reset link ready.';
      note.classList.add('info');
      if (data.reset_token) {
        resetToken = data.reset_token;
        const link = `${API_BASE}/chat?reset=${encodeURIComponent(resetToken)}`;
        $('resetLink').href = link;
        $('resetLink').textContent = link;
        $('resetLinkBox').style.display = '';
      }
      return;
    }
    if (authMode === 'reset') {
      const r = await fetch(`${API_BASE}/api/auth/reset-password`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token: resetToken, password }),
      });
      const data = await r.json();
      if (!r.ok) { note.textContent = data.detail || `Error ${r.status}`; return; }
      resetToken = '';
      $('authPassword').value = '';
      $('regConfirm').value = '';
      $('authEmail').value = lastEmail;
      history.replaceState(null, '', location.pathname);
      setAuthMode('login');
      note.textContent = data.message || 'Password updated. Please log in.';
      note.classList.add('info');
      return;
    }

    const url = authMode === 'register' ? '/api/auth/register' : '/api/auth/login';
    const body = authMode === 'register'
      ? { name, email, password }
      : { email, password };
    const r = await fetch(`${API_BASE}${url}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    if (!r.ok) {
      if (r.status === 409 && authMode === 'register') {
        note.textContent = data.detail || 'Email already registered.';
        setAuthMode('login');
        $('authEmail').value = email;
      } else {
        note.textContent = data.detail || `Error ${r.status}`;
      }
      return;
    }
    finishAuth(data, data.is_new_account
      ? `Account created — welcome, ${data.user.name || data.user.email}!`
      : `Welcome back, ${data.user.name || data.user.email}!`);
  } catch (err) {
    note.textContent = 'Could not reach the server — is it running? ' + err.message;
  } finally {
    btn.disabled = false;
  }
});

function showApp(user) {
  $('authOverlay').style.display = 'none';
  if (user) {
    $('userChip').style.display = 'flex';
    $('userName').textContent = user.name || user.email || 'Account';
    if (user.picture) $('userPic').src = user.picture;
  }
  fetchHealth();
}

function showLogin() {
  $('authOverlay').style.display = 'flex';
  $('userChip').style.display = 'none';
  setAuthMode('register');
}

$('logoutBtn').addEventListener('click', async () => {
  try {
    await fetch(`${API_BASE}/api/auth/logout`, {
      method: 'POST',
      headers: authHeaders(),
    });
  } catch {}
  localStorage.removeItem(AUTH_KEY);
  showLogin();
});

/* ---------------- storage ---------------- */
function loadChats() {
  try { return JSON.parse(localStorage.getItem(STORE_KEY)) || []; }
  catch { return []; }
}
function saveChats() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(chats.slice(-30))); } catch {}
}
function activeChat() { return chats.find(c => c.id === activeId) || null; }

/* ---------------- init ---------------- */
els.tokens.addEventListener('input', () => els.tokLabel.textContent = els.tokens.value);
els.temp.addEventListener('input', () => els.tempLabel.textContent = els.temp.value);
els.send.addEventListener('click', onSend);
els.prompt.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); onSend(); }
});
els.prompt.addEventListener('input', autoGrow);
$('newChat').addEventListener('click', newChat);
$('openSidebar').addEventListener('click', () => { els.sidebar.classList.add('open'); els.scrim.classList.add('show'); });
$('closeSidebar').addEventListener('click', () => els.sidebar.classList.remove('open'));
els.scrim.addEventListener('click', () => { els.sidebar.classList.remove('open'); els.scrim.classList.remove('show'); });
document.querySelectorAll('.inline-chip').forEach(btn =>
  btn.addEventListener('click', () => { els.prompt.value = btn.dataset.fill; els.prompt.focus(); }));

els.tokens.addEventListener('input', () => els.tokLabel.textContent = els.tokens.value);
els.temp.addEventListener('input', () => els.tempLabel.textContent = els.temp.value);

initAuth();
renderHistory();
renderMessages();

function autoGrow() {
  els.prompt.style.height = 'auto';
  els.prompt.style.height = Math.min(els.prompt.scrollHeight, 140) + 'px';
}

async function fetchHealth() {
  try {
    const h = await (await fetch(`${API_BASE}/api/health`)).json();
    const line = `${h.model} · step ${h.step} · ${(h.parameters / 1e6).toFixed(1)}M params`;
    els.modelInfo.textContent = line;
    els.topModel.textContent = h.model;
  } catch {
    els.modelInfo.textContent = 'backend offline — run run_app.bat';
    els.topModel.textContent = 'offline';
    els.status.textContent = 'Backend offline. Start it with run_app.bat, then reload.';
  }
}

/* ---------------- chats ---------------- */
function newChat() {
  activeId = null;
  renderMessages();
  renderHistory();
  closeMobileSidebar();
  els.prompt.focus();
}

function openChat(id) {
  activeId = id;
  renderMessages();
  renderHistory();
  closeMobileSidebar();
}

function deleteChat(id, ev) {
  ev.stopPropagation();
  chats = chats.filter(c => c.id !== id);
  if (activeId === id) activeId = null;
  saveChats();
  renderMessages();
  renderHistory();
}

function closeMobileSidebar() {
  els.sidebar.classList.remove('open');
  els.scrim.classList.remove('show');
}

function renderHistory() {
  els.history.textContent = '';
  for (const chat of [...chats].reverse()) {
    const item = document.createElement('div');
    item.className = 'hist-item' + (chat.id === activeId ? ' active' : '');
    const title = document.createElement('span');
    title.className = 'hist-title';
    title.textContent = chat.title;
    title.addEventListener('click', () => openChat(chat.id));
    const del = document.createElement('button');
    del.className = 'hist-del';
    del.textContent = '🗑';
    del.title = 'Delete chat';
    del.addEventListener('click', (e) => deleteChat(chat.id, e));
    item.append(title, del);
    item.addEventListener('click', () => openChat(chat.id));
    els.history.appendChild(item);
  }
}

/* ---------------- rendering ---------------- */
function addMessageEl(role, text) {
  const row = document.createElement('div');
  row.className = `msg-row ${role}`;
  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = role === 'user' ? 'You' : 'M';
  const col = document.createElement('div');
  col.style.minWidth = '0';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  col.appendChild(bubble);
  if (role === 'bot' && text) {
    const tools = document.createElement('div');
    tools.className = 'msg-tools';
    const copy = document.createElement('button');
    copy.textContent = 'Copy';
    copy.addEventListener('click', () => navigator.clipboard.writeText(text));
    tools.appendChild(copy);
    col.appendChild(tools);
  }
  row.append(avatar, col);
  els.messages.appendChild(row);
  els.messages.scrollTop = els.messages.scrollHeight;
  return { row, bubble };
}

function renderMessages() {
  els.messages.textContent = '';
  const chat = activeChat();
  if (!chat || chat.messages.length === 0) {
    els.messages.appendChild(els.welcome);
    els.welcome.style.display = '';
    return;
  }
  els.welcome.style.display = 'none';
  for (const m of chat.messages) addMessageEl(m.role, m.text);
}

/* ---------------- send ---------------- */
async function onSend() {
  if (busy) return;
  const prompt = els.prompt.value.trim();
  if (!prompt) return;
  busy = true;
  els.send.disabled = true;
  els.prompt.value = '';
  autoGrow();

  let chat = activeChat();
  if (!chat) {
    chat = { id: Date.now().toString(36), title: prompt.slice(0, 42), created: Date.now(), messages: [] };
    chats.push(chat);
    activeId = chat.id;
  }
  chat.messages.push({ role: 'user', text: prompt });

  els.welcome.style.display = 'none';
  addMessageEl('user', prompt);
  const typing = addMessageEl('bot', '');
  typing.bubble.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
  renderHistory();

  try {
    const resp = await fetch(`${API_BASE}/api/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeaders() },
      body: JSON.stringify({
        prompt,
        new_tokens: parseInt(els.tokens.value, 10),
        temperature: parseFloat(els.temp.value),
        top_k: 40,
        seed: 0,
      }),
    });
    const data = await resp.json();
    if (resp.status === 401) {
      localStorage.removeItem(AUTH_KEY);
      showLogin();
      $('authNote').textContent = 'Your session ended — please sign in again.';
      return;
    }
    if (!resp.ok || data.detail) throw new Error(data.detail || `HTTP ${resp.status}`);

    // word-by-word reveal for a streaming feel
    const words = (data.text || '(empty output)').split(/(\s+)/);
    let shown = '';
    typing.bubble.textContent = '';
    for (const w of words) {
      shown += w;
      typing.bubble.textContent = shown;
      els.messages.scrollTop = els.messages.scrollHeight;
      await new Promise(r => setTimeout(r, 12));
    }
    chat.messages.push({ role: 'bot', text: data.text, tokens: data.tokens });
    saveChats();

    const tools = document.createElement('div');
    tools.className = 'msg-tools';
    const copy = document.createElement('button');
    copy.textContent = 'Copy';
    copy.addEventListener('click', () => navigator.clipboard.writeText(data.text || ''));
    const save = document.createElement('button');
    save.textContent = 'Save .txt';
    save.addEventListener('click', () => {
      const blob = new Blob([data.text || ''], { type: 'text/plain' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'story.txt';
      a.click();
      URL.revokeObjectURL(a.href);
    });
    tools.append(copy, save);
    typing.row.lastChild.appendChild(tools);
    els.status.textContent = `Done — ${data.tokens} tokens.`;
  } catch (e) {
    typing.bubble.textContent = '';
    typing.bubble.textContent = `⚠ Generation failed: ${e.message}`;
    typing.bubble.style.color = '#ef4444';
    chat.messages.push({ role: 'bot', text: `⚠ Generation failed: ${e.message}` });
    saveChats();
    els.status.textContent = 'Something went wrong. Is the backend running?';
  } finally {
    busy = false;
    els.send.disabled = false;
    els.prompt.focus();
  }
}
