# Deployment notes (localhost now, Vercel later)

The app is a standard ASGI service (`app/main.py`, FastAPI) plus a static
frontend (`app/static/index.html`). Locally:

```bat
run_app.bat
:: or
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## What can go to Vercel, and what cannot

**Cannot go to Vercel as-is: model inference.**

| Problem | Detail |
| --- | --- |
| Function size limit | Vercel functions are capped around 250 MB compressed. PyTorch (CPU) plus the 100 MB `.pt` checkpoint exceed it. |
| Cold start | Even if it fit, loading `torch` + the model on every cold invocation would take tens of seconds. |
| Duration | Generating 350 tokens takes ~20–30 s on this PC's CPU; Vercel Hobby functions cap at 60 s of execution (configurable up to 300 s on Pro). Tight, and unpredictable under load. |

## Three realistic paths when you want it online

1. **ONNX export + `onnxruntime` (fits Vercel, most work).**
   Export the 8.5M-parameter model to ONNX (~34 MB fp32) and use `onnxruntime`
   instead of PyTorch in the function. Total bundle lands well under the size
   limit. Generation of ~200 tokens per request is realistic; 350 needs
   `maxDuration` raised on a paid plan. Requires code work: export script,
   an ONNX generate loop, and re-verification that outputs match.

2. **Host the backend elsewhere, frontend on Vercel (least work).**
   Deploy `app/main.py` unchanged to Render, Railway, or Hugging Face Spaces
   (all offer a free CPU container tier), set CORS on the API, and deploy
   `app/static/index.html` (or a React version) on Vercel, pointing at the
   backend URL. Free CPU tiers are slow but sufficient for one user.

3. **Keep the backend on this PC, expose it through a tunnel (personal use).**
   Run `run_app.bat` locally and expose it with Cloudflare Tunnel or ngrok.
   Vercel hosts only a static landing page that calls your PC. No cost, but the
   PC must stay on.

## Note on the frontend

`app/static/index.html` calls same-origin endpoints (`/api/generate`,
`/api/health`). When the API is hosted separately from the page, set the base
URL in the page's `apiBase` and enable CORS on the backend.
