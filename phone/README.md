# StoryRAM on Android Phone (browser)

This folder contains everything needed to use the model from an **Android phone browser**.

## How it works
- The model runs on your **Windows PC** (CPU).
- The phone only needs a browser and **same Wi-Fi** as the PC.
- No app installation, no internet, no cloud.

## What is in this folder
| File | Purpose |
| --- | --- |
| `mobile_server.py` | Local web server + mobile web page (standard library only) |
| `start_phone_server.bat` | One-click launcher using the project's `.venv` |
| `find_ip.bat` | Shows the PC's IPv4 address to type in the phone browser |
| `models/general_v2.pt` | The trained general-story model on expanded clean data (8,546,816 parameters) |
| `tokenizer_real.json` | The matching 8,192-token BPE tokenizer |
| `model.py`, `sft_utils.py`, `tokenizer_utils.py` | Code needed by the server (copies) |

The parent folder's `.venv` is used for Python/PyTorch — keep this folder inside `D:\AIRDC\Model`.

## Steps

### 1. Start the server on the PC
Double-click **`start_phone_server.bat`**.

First run: Windows Firewall may ask for permission — allow access on **private networks**.

You should see:
```
Model loaded: ... | step 733 | 8,546,816 parameters
Open on phone: http://<PC-IP>:8000
From this PC:  http://localhost:8000
```

### 2. Find the PC's IP address
In Command Prompt:
```bat
ipconfig
```
Look for **IPv4 Address** under your Wi-Fi adapter, e.g. `192.168.1.23`.

### 3. Open on Android
In Chrome on your phone, go to:
```
http://192.168.1.23:8000
```
Replace the IP with yours.

### 4. Use it
- Type a story prompt (or tap a quick chip).
- Choose length (350 recommended) and creativity (0.8 recommended).
- Tap **Generate story** and wait ~20–30 seconds.
- Tip: Chrome menu → **Add to Home screen** to use it like an app.

Good prompts:
```
Write a story about a brave cat in a big city
Write a story about a girl who found a magic map
Write a story about a robot who wants to be a doctor
```

## Controls / API
The page calls:
```
POST /generate
{"prompt": "...", "new_tokens": 350, "temperature": 0.8, "top_k": 40}
```
Response:
```
{"text": "...", "tokens": 123, "step": 733}
```
`GET /health` returns `{"ok":true}`.

## Manual start (advanced)
```bat
cd /d D:\AIRDC\Model
.venv\Scripts\activate.bat
python phone\mobile_server.py --host 0.0.0.0 --port 8000 --new-tokens 350
```
Options: `--checkpoint`, `--tokenizer`, `--port`, `--new-tokens`, `--temperature`, `--top-k`, `--device`.

To use the DPO model instead:
```bat
python phone\mobile_server.py --checkpoint checkpoints\dpo_clean.pt --new-tokens 200
```

## Troubleshooting
- **Phone cannot connect:** check both devices are on the same Wi-Fi; confirm the IP with `ipconfig`; allow Python through Windows Firewall (private networks).
- **Port in use:** add `--port 8001` and open `http://192.168.1.23:8001`.
- **Slow reply:** CPU generation of 350 tokens takes ~20–30 s; lower the length slider.
- **Server closes:** read the error in the Command Prompt window. Make sure the parent `.venv` exists.
- **Nonsense / off-topic:** the model is tiny; phrase prompts as simple story requests.

## Safety
The server listens on your local network with **no authentication**. Only use it on a trusted Wi-Fi network. Press Ctrl+C (or close the window) to stop it.
