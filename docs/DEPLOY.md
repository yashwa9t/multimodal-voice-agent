# Running the server close to the AI (the biggest latency fix)

## Free option: GitHub Codespaces (no card needed)

A codespace is a temporary Linux machine in GitHub's cloud, created from your repo.
Personal GitHub accounts include free monthly usage; this project needs about 1-2 hours of it.

1. **Pick a US region first**: github.com -> Settings -> Codespaces -> Region -> *US West* (or *US East*).
   Otherwise GitHub picks the region nearest to you (from India: Southeast Asia), which defeats the purpose.
2. Push the repo (private is fine). On the repo page: **Code -> Codespaces -> Create codespace on main**.
   Because of `.devcontainer/devcontainer.json`, GitHub asks for `DEEPGRAM_API_KEY` and `VLM_API_KEY`
   (stored as Codespaces secrets, never in the repo), installs Python 3.12 + requirements and creates `.env`.
3. In the codespace terminal:
   ```
   python -m scripts.check_providers --models gemini-3.5-flash-lite,gemini-3.1-flash-lite
   python -m bench.make_test_assets
   python -m bench.run_ablation --runs 12
   python -m bench.run_latency_bench --runs 30 --barge-in 10
   ```
   The benchmark client runs on the same machine, so these numbers contain no India<->US hop.
   If `check_providers` shows a Deepgram round trip above ~40 ms, try the other US region.
4. Download `bench/results/` (right-click -> Download) or commit it, then **delete the codespace**
   (github.com/codespaces) so it stops using your free hours.

For the browser demo, the forwarded port 8000 gets an https link (mic + camera work). Your own
browser in India then adds one round trip to what you hear; say so in the report.


Every reply makes three calls to cloud AI services (speech-to-text, vision model,
text-to-speech). From India to US-hosted services each round trip costs roughly
220–250 ms, so the network alone can eat ~750 ms per reply. Running the server
in the same region as the services turns three ocean crossings into one (your
browser ↔ the server).

```
laptop in India (today)            server in a US cloud region
browser ─ server ══ASR══ US         browser ══════ server ─ASR─ US
                 ══VLM══ US                               ─VLM─ US
                 ══TTS══ US                               ─TTS─ US
3 slow round trips per reply        1 slow round trip, 3 fast ones
```

## Option A: a small cloud VM (any provider)

1. Create a small Linux VM (2 vCPU is plenty: the server does no heavy compute)
   in a US region near Deepgram and Gemini, e.g. Google Cloud `us-central1`.
2. On the VM:
   ```bash
   sudo apt-get update && sudo apt-get install -y python3-venv git
   git clone <your repo> agent && cd agent
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   nano .env            # paste your keys (never commit this file)
   python -m scripts.check_providers
   python -m app        # listens on port 8000
   ```
3. Browsers only give microphone/camera access to `https://` pages (or localhost).
   The quickest HTTPS URL is a temporary Cloudflare tunnel, run on the VM:
   ```bash
   cloudflared tunnel --url http://localhost:8000
   ```
   It prints an `https://<random>.trycloudflare.com` address: open that in Chrome.
4. Or with Docker: `docker compose up --build -d`.

## Option B: measure the system itself, from inside the region

For the benchmark, run the benchmark client **on the same VM** as the server:
```bash
python -m bench.make_test_assets
python -m bench.run_latency_bench --runs 30 --barge-in 10
python -m bench.run_ablation --runs 12
```
This measures the pipeline without your home internet. Report it as "server
region, client in the same region", and separately report what you measured
from the browser in India. Never mix the two numbers.

## Option C: keep the server in India, move speech to India

Sarvam AI hosts speech-to-text and text-to-speech in India (their own claims:
under 150 ms to first word, under 250 ms to first audio). Adding them as
providers would keep two of the three calls in the country. Not implemented yet;
the provider interfaces in `app/asr/` and `app/tts/` are where it would go.

## Checklist before recording the demo
- [ ] `python -m scripts.check_providers` passes on the machine that runs the server
- [ ] keep `VLM_REASONING_EFFORT=minimal` and `VLM_MEDIA_RESOLUTION=low`
- [ ] headphones on (cleaner barge-in), quiet room
- [ ] `GET /api/metrics` reset (`POST /api/metrics/reset`) before the measured run
