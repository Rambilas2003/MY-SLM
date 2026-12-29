# Google sign-in setup (one-time, ~5 minutes)

StoryRAM uses **Google Identity Services**: the browser shows the official
Google button, Google returns a signed ID token, and the Python backend
verifies it against Google's public keys before creating the account and
session. No client secret and no backend redirect URLs are needed.

## 1. Create the OAuth Client ID

1. Go to <https://console.cloud.google.com/> and sign in with your Google account.
2. Create a project (any name, e.g. `storyram`).
3. **APIs & Services → OAuth consent screen**
   - User type: **External**, fill in an app name (`StoryRAM`) and your email.
   - Scopes: none needed beyond the defaults.
   - Test users: add your own Gmail address while the app is in *Testing* mode.
4. **APIs & Services → Credentials → Create credentials → OAuth client ID**
   - Application type: **Web application**
   - **Authorized JavaScript origins** (exactly):
     - `http://localhost:8000`
     - `http://127.0.0.1:8000`
     - (add `http://localhost:5500` too if you serve the frontend with Live Server)
   - No redirect URIs needed.
5. Copy the Client ID (looks like `1234567890-abcdefg.apps.googleusercontent.com`).

## 2. Give it to the app

Save the Client ID in this file (create it):

```
D:\AIRDC\Model\app\google_client_id.txt
```

(single line, just the ID) — or set the `GOOGLE_CLIENT_ID` environment
variable instead. Then restart the server and reload the page.

## 3. What happens at runtime

- First sign-in creates the account in `app/storyram.db` (SQLite), keyed by
  your Google account ID (`sub`), storing name/email/picture.
- A 30-day session token is issued; the browser keeps it in
  `localStorage` and sends it as `Authorization: Bearer …` on every
  `/api/generate` request. Sessions are stored server-side and can be
  revoked (Log out deletes the session row).
- `/api/generate` returns 401 without a valid session; the UI then shows the
  sign-in screen again.

## Notes

- Requires internet on the PC: the browser loads Google's button script and
  the backend fetches Google's JWKS to verify signatures.
- Accounts in **Testing** mode can only sign in with emails listed as test
  users — add yours, or set the consent screen to **In production**.
- To reset all accounts/sessions, delete `app/storyram.db` and restart.
