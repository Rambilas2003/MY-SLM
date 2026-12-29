"""Local web server that lets an Android phone chat with StoryRAM-10M.

The model runs on this Windows PC. The phone only needs a browser on the same Wi-Fi.
No extra Python packages are required (standard library http.server only).
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from model import Config, MiniGPT
from sft_utils import build_free_prompt
from tokenizer_utils import load_tokenizer

HERE = Path(__file__).resolve().parent

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>StoryRAM Story Phone</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, sans-serif; margin: 0; padding: 16px; max-width: 720px;
         margin-left: auto; margin-right: auto; background: #f7f7f8; color: #202124; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { font-size: 13px; color: #666; margin-bottom: 16px; }
  textarea { width: 100%; min-height: 96px; box-sizing: border-box; padding: 12px;
             font-size: 16px; border-radius: 10px; border: 1px solid #ccc; resize: vertical; }
  .row { display: flex; gap: 12px; align-items: center; margin: 12px 0; flex-wrap: wrap; }
  label { font-size: 14px; }
  input[type=range] { flex: 1; min-width: 120px; }
  button { background: #1a73e8; color: white; border: 0; border-radius: 10px;
           padding: 12px 20px; font-size: 16px; font-weight: 600; width: 100%; }
  button[disabled] { background: #9aa0a6; }
  .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  .chip { background: #e8f0fe; color: #1a73e8; border: 0; border-radius: 16px;
          padding: 6px 12px; font-size: 13px; }
  pre { white-space: pre-wrap; word-wrap: break-word; background: white; border: 1px solid #ddd;
        border-radius: 10px; padding: 14px; font-size: 16px; line-height: 1.45; min-height: 80px; }
  .status { font-size: 13px; color: #666; margin: 8px 0; }
  .footer { font-size: 12px; color: #888; margin-top: 20px; }
</style>
</head>
<body>
<h1>StoryRAM Story Phone</h1>
<div class="sub">Tiny 8.5M-parameter model running on your PC. Same Wi-Fi required.</div>

<div class="chips">
  <button class="chip" onclick="setPrompt('Write a story about a brave cat in a big city')">brave cat</button>
  <button class="chip" onclick="setPrompt('Write a story about a girl who found a magic map')">magic map</button>
  <button class="chip" onclick="setPrompt('Write a story about a boy who slapped his boss')">boss story</button>
  <button class="chip" onclick="setPrompt('Write a story about a robot who wants to be a doctor')">robot doctor</button>
</div>

<textarea id="prompt" placeholder="Write a story about...">Write a story about a brave cat in a big city</textarea>
<div class="row">
  <label>Length <span id="tokLabel">__DEFAULT_TOKENS__</span></label>
  <input id="tokens" type="range" min="50" max="512" step="10" value="__DEFAULT_TOKENS__"
         oninput="document.getElementById('tokLabel').textContent=this.value">
</div>
<div class="row">
  <label>Creativity <span id="tempLabel">0.8</span></label>
  <input id="temp" type="range" min="0.2" max="1.5" step="0.1" value="0.8"
         oninput="document.getElementById('tempLabel').textContent=this.value">
</div>
<button id="go" onclick="generate()">Generate story</button>
<div class="status" id="status">Ready.</div>
<pre id="result">Your story will appear here.</pre>
<div class="footer">Tip: Chrome menu &rarr; "Add to Home screen" makes this feel like an app.
Generation on CPU takes about 20&ndash;30 seconds.</div>

<script>
function setPrompt(p) { document.getElementById('prompt').value = p; }
async function generate() {
  const btn = document.getElementById('go');
  const status = document.getElementById('status');
  const result = document.getElementById('result');
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) { status.textContent = 'Please type a prompt.'; return; }
  btn.disabled = true; status.textContent = 'Generating... please wait 20-30 s';
  result.textContent = '';
  try {
    const resp = await fetch('/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        prompt: prompt,
        new_tokens: parseInt(document.getElementById('tokens').value),
        temperature: parseFloat(document.getElementById('temp').value),
        top_k: 40
      })
    });
    const data = await resp.json();
    if (data.error) { status.textContent = 'Error: ' + data.error; return; }
    result.textContent = data.text;
    status.textContent = 'Done - ' + data.tokens + ' tokens (model step ' + data.step + ')';
  } catch (e) {
    status.textContent = 'Connection failed: ' + e;
  } finally { btn.disabled = false; }
}
</script>
</body>
</html>
"""


class StoryHandler(BaseHTTPRequestHandler):
    model = None
    tokenizer = None
    eos = None
    default_tokens = 350
    device = 'cpu'

    def log_message(self, fmt, *args):
        print('%s - %s' % (self.address_string(), fmt % args), flush=True)

    def _send(self, code, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/health'):
            self._send(200, b'{"ok":true}', 'application/json')
        elif self.path in ('/', '/index.html'):
            page = PAGE.replace('__DEFAULT_TOKENS__', str(self.default_tokens))
            self._send(200, page.encode('utf-8'), 'text/html; charset=utf-8')
        else:
            self._send(204, b'', 'text/plain')

    def do_POST(self):
        if self.path != '/generate':
            self._send(404, b'{"error":"not found"}', 'application/json')
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > 16384:
                raise ValueError('invalid request length')
            data = json.loads(self.rfile.read(length).decode('utf-8'))
            prompt = str(data.get('prompt', '')).strip()
            if not prompt:
                raise ValueError('prompt is empty')
            new_tokens = max(1, min(512, int(data.get('new_tokens', self.default_tokens))))
            temperature = max(0.1, min(2.0, float(data.get('temperature', 0.8))))
            top_k = max(1, min(100, int(data.get('top_k', 40))))

            torch.manual_seed(int(time.time() * 1000) % (2 ** 32))
            ids = [self.tokenizer.token_to_id('[BOS]')] + self.tokenizer.encode(
                build_free_prompt(prompt)).ids
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.model.generate(x, max_new_tokens=new_tokens,
                                      temperature=temperature, top_k=top_k)[0].tolist()
            out = out[len(ids):]
            if self.eos in out:
                out = out[:out.index(self.eos)]
            text = self.tokenizer.decode(out, skip_special_tokens=True)
            payload = json.dumps({'text': text, 'tokens': len(out),
                                  'step': getattr(self.model, '_step', 0)},
                                 ensure_ascii=False).encode('utf-8')
            self._send(200, payload, 'application/json')
        except Exception as exc:
            self._send(400, json.dumps({'error': str(exc)}).encode('utf-8'), 'application/json')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--checkpoint', default=str(HERE / 'models' / 'general_v2.pt'))
    p.add_argument('--tokenizer', default=str(HERE / 'tokenizer_real.json'))
    p.add_argument('--new-tokens', type=int, default=350)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    model = MiniGPT(Config(**checkpoint['config'])).to(args.device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    model._step = checkpoint.get('step', 0)
    tokenizer = load_tokenizer(args.tokenizer)

    StoryHandler.model = model
    StoryHandler.tokenizer = tokenizer
    StoryHandler.eos = tokenizer.token_to_id('[EOS]')
    StoryHandler.default_tokens = args.new_tokens
    StoryHandler.device = args.device

    server = HTTPServer((args.host, args.port), StoryHandler)
    print(f'Model loaded: {args.checkpoint} | step {model._step} | '
          f'{checkpoint.get("parameters", 0):,} parameters', flush=True)
    print(f'Open on phone: http://<PC-IP>:{args.port}', flush=True)
    print(f'From this PC:  http://localhost:{args.port}', flush=True)
    print('Press Ctrl+C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.', flush=True)
        server.server_close()


if __name__ == '__main__':
    main()
