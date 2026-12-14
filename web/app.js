'use strict';
// Browser client: captures mic + webcam, streams them to the server over one
// WebSocket, plays the streamed reply, and measures latency on the client's own
// clock (the most honest number: it includes the network both ways).

const $ = (id) => document.getElementById(id);
const VIDEO_WIDTH = 512;      // frames are downscaled here before sending (stage-1 filtering)
const EDGE_GATE = 2.5;        // mean abs pixel diff (0-255) on a 16x12 thumbnail below which a frame is "unchanged"
const HEARTBEAT_MS = 1000;    // still send one frame per second when nothing changes
const TARGET_MS = 500;

const S = {
  ws: null, running: false, muted: false,
  stream: null, capCtx: null, playCtx: null, capNode: null, playNode: null,
  audioSeq: 0, videoSeq: 0, captureTimes: new Map(),
  turns: new Map(), cancelled: new Set(), metrics: new Map(),
  pendingStop: null, lastTextSentAt: null, outRate: 24000,
  videoTimer: null, pingTimer: null, lastSig: null, lastVideoSent: 0,
  stats: { e2e: [], bargeStop: [], videoSent: 0, videoSkipped: 0 },
  draftEl: null, lastTurnId: null,
};

// ------------------------------------------------------------------ helpers
const round = (x) => (x == null ? null : Math.round(x * 10) / 10);
function send(obj) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(obj)); }
function toast(msg) {
  const t = $('toast'); t.textContent = msg; t.classList.remove('hidden');
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add('hidden'), 6000);
}
function pct(arr, p) {
  if (!arr.length) return null;
  const a = [...arr].sort((x, y) => x - y);
  const idx = (a.length - 1) * p / 100, lo = Math.floor(idx), hi = Math.ceil(idx);
  return a[lo] + (a[hi] - a[lo]) * (idx - lo);
}
function fmt(ms) { return ms == null ? '–' : `${Math.round(ms)} ms`; }
function turn(id) {
  if (!S.turns.has(id)) S.turns.set(id, { id, speechEndSeq: -1, text: '' });
  return S.turns.get(id);
}
function setState(state) {
  const b = $('stateBadge');
  const labels = { idle: 'idle', listening: 'listening', user: 'you are speaking', thinking: 'thinking…', speaking: 'bot speaking', reconnecting: 'reconnecting…' };
  b.textContent = labels[state] || state; b.className = 'state-badge ' + state;
}

// ---------------------------------------------------------------- start/stop
async function start() {
  // Create audio contexts synchronously inside the click handler (autoplay policy).
  S.capCtx = new AudioContext({ latencyHint: 'interactive' });
  S.playCtx = new AudioContext({ sampleRate: 24000, latencyHint: 'interactive' });
  try {
    await connect();
    const audio = { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 };
    try {
      S.stream = await navigator.mediaDevices.getUserMedia({
        audio, video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
      });
    } catch (camErr) {
      // no camera / camera blocked / camera busy in another app: keep going voice-only
      S.stream = await navigator.mediaDevices.getUserMedia({ audio });
      toast('Camera unavailable (' + (camErr.name || camErr) + '): running voice-only');
    }
  } catch (e) {
    toast('Could not start: ' + (e.message || e));
    await stop();
    return;
  }
  $('video').srcObject = S.stream;
  await S.capCtx.resume(); await S.playCtx.resume();

  await S.capCtx.audioWorklet.addModule('/static/capture-worklet.js');
  const src = S.capCtx.createMediaStreamSource(S.stream);
  S.capNode = new AudioWorkletNode(S.capCtx, 'capture-processor', { processorOptions: { targetRate: 16000, frameSize: 512 } });
  S.capNode.port.onmessage = onCaptureFrame;
  const mute = S.capCtx.createGain(); mute.gain.value = 0; // keep the node pulled without hearing yourself
  src.connect(S.capNode).connect(mute).connect(S.capCtx.destination);

  await S.playCtx.audioWorklet.addModule('/static/playback-worklet.js');
  S.playNode = new AudioWorkletNode(S.playCtx, 'playback-processor', { outputChannelCount: [1] });
  S.playNode.port.onmessage = onPlaybackEvent;
  S.playNode.connect(S.playCtx.destination);

  S.running = true;
  startVideo();
  S.pingTimer = setInterval(() => send({ type: 'ping', id: performance.now() }), 3000);
  $('startBtn').textContent = 'Stop'; $('startBtn').className = 'danger';
  $('muteBtn').disabled = false; $('sendBtn').disabled = false;
  setState('listening');
}

async function stop() {
  S.running = false;
  clearInterval(S.videoTimer); clearInterval(S.pingTimer);
  if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
  if (S.ws) { try { S.ws.close(); } catch (_) {} }
  for (const c of [S.capCtx, S.playCtx]) { if (c) { try { await c.close(); } catch (_) {} } }
  Object.assign(S, { stream: null, capCtx: null, playCtx: null, capNode: null, playNode: null, ws: null });
  $('startBtn').textContent = 'Start'; $('startBtn').className = 'primary';
  $('muteBtn').disabled = true; $('sendBtn').disabled = true;
  setState('idle');
}

function connect() {
  return new Promise((resolve, reject) => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { $('connDot').classList.add('on'); resolve(); };
    ws.onerror = () => reject(new Error('WebSocket connection failed (is the server running?)'));
    ws.onclose = () => {
      $('connDot').classList.remove('on');
      if (S.ws === ws && S.running) reconnect(); // network blip / server restart: don't give up
    };
    ws.onmessage = onMessage;
    S.ws = ws;
  });
}

// The connection dropped while running: keep the mic, camera and audio graph alive, reopen the
// WebSocket with exponential backoff, then send the conversation so far so the assistant keeps
// its context. Audio captured while offline is dropped (only fresh audio matters in a live call).
async function reconnect() {
  if (S.reconnecting) return;
  S.reconnecting = true;
  if (S.playNode) S.playNode.port.postMessage({ type: 'flush' }); // stale bot audio must not play on
  setState('reconnecting');
  for (let attempt = 0; S.running && attempt < 8; attempt++) {
    await new Promise((r) => setTimeout(r, Math.min(4000, 250 * 2 ** attempt)));
    if (!S.running) break;
    toast(`Connection lost: reconnecting (try ${attempt + 1})…`);
    try {
      S.audioSeq = 0; S.videoSeq = 0; S.captureTimes.clear(); // a new server session numbers from 0
      await connect();
      send({ type: 'restore_history', turns: conversationSoFar() });
      S.reconnects = (S.reconnects || 0) + 1;
      toast('Reconnected: conversation restored');
      setState('listening');
      S.reconnecting = false;
      return;
    } catch (_) { /* try again */ }
  }
  S.reconnecting = false;
  if (S.running) { toast('Could not reconnect to the server'); stop(); }
}

function conversationSoFar() {
  const turns = [];
  document.querySelectorAll('#log .msg').forEach((el) => {
    if (el.classList.contains('draft')) return;
    const role = el.classList.contains('user') ? 'user' : el.classList.contains('bot') ? 'assistant' : null;
    const text = (el.firstChild && el.firstChild.nodeType === 3 ? el.firstChild.textContent : el.textContent || '').trim();
    if (role && text) turns.push({ role, text });
  });
  return turns.slice(-12);
}

// ------------------------------------------------------------------- uplink
function onCaptureFrame(e) {
  let pcm = new Int16Array(e.data);
  if (S.muted) pcm = new Int16Array(pcm.length); // keep the stream flowing (VAD/ASR stay in sync)
  // mic level meter
  let sum = 0; for (let i = 0; i < pcm.length; i += 4) sum += Math.abs(pcm[i]);
  $('micLevel').style.width = Math.min(100, (sum / (pcm.length / 4)) / 60) + '%';
  if (!S.ws || S.ws.readyState !== 1) return;
  const seq = S.audioSeq++;
  const out = new Uint8Array(5 + pcm.byteLength);
  out[0] = 1;
  new DataView(out.buffer).setUint32(1, seq, true);
  out.set(new Uint8Array(pcm.buffer), 5);
  S.ws.send(out);
  S.captureTimes.set(seq, performance.now()); // the moment this 32 ms of audio was captured
  S.captureTimes.delete(seq - 4000);
}

function startVideo() {
  const video = $('video');
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  const tiny = document.createElement('canvas'); tiny.width = 16; tiny.height = 12;
  const tctx = tiny.getContext('2d', { willReadFrequently: true });
  const tick = () => {
    if (!S.running || video.readyState < 2 || !S.ws || S.ws.readyState !== 1) return;
    if (S.ws.bufferedAmount > 256 * 1024) return; // congestion: audio has priority, drop video
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return;
    canvas.width = VIDEO_WIDTH; canvas.height = Math.round(VIDEO_WIDTH * vh / vw);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    // Edge filter: skip frames that look the same as the last one we sent.
    tctx.drawImage(canvas, 0, 0, 16, 12);
    const d = tctx.getImageData(0, 0, 16, 12).data;
    const now = performance.now();
    if ($('edgeGate').checked && S.lastSig) {
      let diff = 0, n = 0;
      for (let i = 0; i < d.length; i += 4) { diff += Math.abs(d[i] - S.lastSig[i]) + Math.abs(d[i + 1] - S.lastSig[i + 1]) + Math.abs(d[i + 2] - S.lastSig[i + 2]); n += 3; }
      if (diff / n < EDGE_GATE && now - S.lastVideoSent < HEARTBEAT_MS) { S.stats.videoSkipped++; updateVideoStats(); return; }
    }
    S.lastSig = new Uint8ClampedArray(d); S.lastVideoSent = now;
    canvas.toBlob(async (blob) => {
      if (!blob || !S.ws || S.ws.readyState !== 1) return;
      const ab = await blob.arrayBuffer();
      const out = new Uint8Array(5 + ab.byteLength);
      out[0] = 2; new DataView(out.buffer).setUint32(1, S.videoSeq++, true);
      out.set(new Uint8Array(ab), 5);
      S.ws.send(out);
      S.stats.videoSent++; updateVideoStats();
    }, 'image/jpeg', 0.75);
  };
  const restart = () => { clearInterval(S.videoTimer); S.videoTimer = setInterval(tick, 1000 / Number($('fpsSel').value)); };
  $('fpsSel').onchange = restart;
  restart();
}

// ----------------------------------------------------------------- downlink
function onMessage(ev) {
  if (typeof ev.data !== 'string') { onAudio(ev.data); return; }
  const m = JSON.parse(ev.data);
  switch (m.type) {
    case 'ready': onReady(m); break;
    case 'vad': onVad(m); break;
    case 'transcript': onTranscript(m); break;
    case 'turn_start': onTurnStart(m); break;
    case 'bot_text': onBotText(m); break;
    case 'turn_end': onTurnEnd(m); break;
    case 'interrupt': onInterrupt(m); break;
    case 'metrics': onMetrics(m); break;
    case 'vision': onVision(m); break;
    case 'pong': $('rtt').textContent = fmt(performance.now() - m.id); break;
    case 'error': addMsg('error', `${m.source}: ${m.message}`); toast(`${m.source}: ${m.message}`); break;
  }
}

function onReady(m) {
  S.outRate = m.output_sample_rate;
  const p = m.providers;
  const tt = m.turn_taking.detector === 'flux' ? 'turns: Deepgram Flux' : `pause ${m.turn_taking.eager_pause_ms}ms / end ${m.turn_taking.end_silence_ms}ms`;
  $('providers').textContent = `vad=${p.vad} · asr=${p.asr} · vlm=${p.vlm} · tts=${p.tts} · ${tt}${m.ack_enabled ? ' · ack on' : ''}`;
}

function onAudio(buf) {
  const dv = new DataView(buf);
  if (dv.getUint8(0) !== 1 || !S.playNode) return;
  const id = dv.getUint32(4, true);
  const isAck = (dv.getUint8(1) & 1) === 1; // acknowledgment clip, not the answer
  if (S.cancelled.has(id)) return;
  const t = turn(id);
  if (!isAck && t.firstAudioRecv == null) t.firstAudioRecv = performance.now();
  t.drained = false; // more audio queued: an earlier "drained" was just a network underrun
  const pcm = new Int16Array(buf, 8);
  let f = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
  if (S.playCtx.sampleRate !== S.outRate) f = resampleLinear(f, S.outRate, S.playCtx.sampleRate);
  S.playNode.port.postMessage({ type: 'chunk', turn: id, data: f, ack: isAck }, [f.buffer]);
}

function resampleLinear(x, from, to) {
  const n = Math.round(x.length * to / from), y = new Float32Array(n), r = from / to;
  for (let i = 0; i < n; i++) { const p = i * r, j = Math.floor(p), a = p - j; y[i] = (x[j] || 0) * (1 - a) + (x[j + 1] || 0) * a; }
  return y;
}

function onPlaybackEvent(e) {
  const m = e.data;
  if (m.type === 'started') {
    const t = turn(m.turn);
    if (t.firstSound != null) return;
    t.firstSound = performance.now(); // acknowledgment clip or answer, whichever played first
    send({ type: 'playback_started', turn_id: m.turn });
    setState('speaking');
  } else if (m.type === 'content') {
    const t = turn(m.turn);
    if (t.playStart != null) return;
    t.playStart = performance.now();
    // End-to-end on ONE clock: capture time of the last voiced mic frame -> first answer sample rendered.
    const ref = t.speechEndSeq >= 0 ? S.captureTimes.get(t.speechEndSeq) : t.textSentAt;
    const outLat = ((S.playCtx.outputLatency || 0) + (S.playCtx.baseLatency || 0)) * 1000;
    if (ref != null) {
      t.e2e = t.playStart - ref;
      t.e2eSound = (t.firstSound != null ? t.firstSound : t.playStart) - ref;
      S.stats.e2e.push(t.e2e);
      send({
        type: 'client_metrics', turn_id: m.turn,
        e2e_ttfab_ms: round(t.e2e),
        e2e_first_sound_ms: round(t.e2eSound),
        output_latency_ms: round(outLat),
        e2e_ttfab_incl_output_ms: round(t.e2e + outLat),
        first_audio_network_ms: t.firstAudioRecv != null ? round(t.firstAudioRecv - ref) : null,
      });
      showTtfab(t.e2e, t.e2eSound);
      renderWaterfall(m.turn);
      renderStats();
    }
  } else if (m.type === 'drained') {
    const t = turn(m.turn);
    t.drained = true;
    if (t.ended) { send({ type: 'playback_ended', turn_id: m.turn }); setState('listening'); }
  } else if (m.type === 'stopped' && S.pendingStop) {
    const ms = performance.now() - S.pendingStop.t0;
    S.stats.bargeStop.push(ms);
    $('bargeLast').textContent = fmt(ms + 0); // client part only; server part comes via metrics
    send({ type: 'playback_stopped', turn_id: S.pendingStop.turn, client_stop_ms: round(ms), played_ms: round(m.played / S.playCtx.sampleRate * 1000) });
    S.pendingStop = null;
  }
}

function onVad(m) {
  if (m.state === 'speaking') setState('user');
  else if (m.state === 'stopped') setState('thinking');
}

function onTranscript(m) {
  if (!m.text) return;
  if (!S.draftEl) S.draftEl = addMsg('user draft', m.text);
  else S.draftEl.firstChild.textContent = m.text;
}

function onTurnStart(m) {
  const t = turn(m.turn_id);
  t.speechEndSeq = m.speech_end_seq;
  if (m.speech_end_seq < 0) t.textSentAt = S.lastTextSentAt;
  if (S.draftEl) { S.draftEl.remove(); S.draftEl = null; }
  const seen = m.vision === 'description' ? 'camera view described ahead' : `${m.frames} frame(s) attached`;
  addMsg('user', m.user_text, `${seen}${m.speculative ? ' · speculative start' : ''}`);
  t.el = addMsg('bot', '');
  S.lastTurnId = m.turn_id;
  setState('thinking');
}

function onBotText(m) {
  const t = turn(m.turn_id);
  t.text += m.text;
  if (t.el) t.el.firstChild.textContent = t.text;
  scrollLog();
}

function onTurnEnd(m) {
  const t = turn(m.turn_id);
  t.ended = true;
  if (m.interrupted && t.el) t.el.classList.add('interrupted');
  if (m.error && t.el && !t.text) t.el.firstChild.textContent = '(error: see message above)';
  if (!m.interrupted && (t.drained || t.firstAudioRecv == null)) { send({ type: 'playback_ended', turn_id: m.turn_id }); setState('listening'); }
}

function onInterrupt(m) {
  S.cancelled.add(m.turn_id);
  S.pendingStop = { turn: m.turn_id, t0: performance.now() };
  if (S.playNode) S.playNode.port.postMessage({ type: 'flush' });
  const t = turn(m.turn_id);
  if (t.el) t.el.classList.add('interrupted');
  setState('user');
}

function onMetrics(m) {
  S.metrics.set(m.turn_id, m);
  if (m.turn_id === S.lastTurnId || m.barge_client_ack_ms != null) {
    if (m.ttfab_server_ms != null) $('ttfabServer').textContent = fmt(m.ttfab_server_ms);
    if (m.ttfab_after_endpoint_ms != null) $('ttfabEndpoint').textContent = fmt(m.ttfab_after_endpoint_ms);
    if (m.barge_client_ack_ms != null) $('bargeLast').textContent = `${fmt(m.barge_client_ack_ms)} (detect→stopped)`;
    if (m.frames_sent != null) $('vTurn').textContent = `${m.frames_sent} (vs ${m.frames_in_window} raw)`;
    // only switch the waterfall to a turn once its first audio has gone out (complete breakdown)
    if (m.ttfab_server_ms != null) renderWaterfall(m.turn_id);
  }
  renderStats();
}

function onVision(m) {
  $('vRecv').textContent = m.frames_received;
  $('vKept').textContent = m.keyframes_kept;
  $('vRed').textContent = m.reduction_pct + ' %';
  $('vMs').textContent = m.avg_feature_ms + ' ms';
}
function updateVideoStats() { $('vSent').textContent = S.stats.videoSent; $('vSkipped').textContent = S.stats.videoSkipped; }

// ---------------------------------------------------------------- rendering
function addMsg(cls, text, meta) {
  const el = document.createElement('div');
  el.className = 'msg ' + cls;
  el.appendChild(document.createTextNode(text));
  if (meta) { const s = document.createElement('span'); s.className = 'meta'; s.textContent = meta; el.appendChild(s); }
  $('log').appendChild(el); scrollLog();
  return el;
}
function scrollLog() { const l = $('log'); l.scrollTop = l.scrollHeight; }

function showTtfab(ms, soundMs) {
  const v = $('ttfabBig');
  v.textContent = `${Math.round(ms)} ms`;
  v.title = soundMs != null && soundMs < ms - 5 ? `first sound (acknowledgment) after ${Math.round(soundMs)} ms` : '';
  $('firstSound').textContent = soundMs != null && soundMs < ms - 5 ? fmt(soundMs) : '–';
  v.className = 'value ' + (ms < TARGET_MS ? 'good' : ms < TARGET_MS * 1.6 ? 'warn' : 'bad');
}

const SEG_CLASS = { 'VAD: pause detected': 'vad', 'ASR: finalize transcript': 'asr', 'VLM: time to first token': 'llm', 'First speakable chunk': 'chunk', 'TTS: time to first audio': 'tts', 'VAD: end of turn confirmed': 'vad' };

function renderWaterfall(turnId) {
  const m = S.metrics.get(turnId);
  const t = S.turns.get(turnId);
  const rows = [];
  if (m) for (const s of m.segments || []) rows.push({ label: s.label, start: s.start, end: s.end, cls: SEG_CLASS[s.label] || '' });
  if (m && m.markers) for (const mk of m.markers) rows.push({ label: mk.kind === 'ack' ? 'Acknowledgment leaves server' : 'Answer audio leaves server', start: 0, end: mk.at, cls: 'tts' });
  if (t && t.e2eSound != null && t.e2eSound < t.e2e - 5) rows.push({ label: 'You hear "Hmm." (acknowledgment)', start: 0, end: t.e2eSound, cls: 'asr' });
  if (t && t.e2e != null) rows.push({ label: 'You hear the answer (client clock)', start: 0, end: t.e2e, cls: 'client' });
  if (!rows.length) return;
  const max = Math.max(TARGET_MS * 1.2, ...rows.map((r) => r.end)) * 1.05;
  const wf = $('waterfall');
  wf.innerHTML = '';
  for (const r of rows) {
    const row = document.createElement('div'); row.className = 'wf-row';
    const name = document.createElement('div'); name.className = 'name'; name.textContent = r.label;
    const track = document.createElement('div'); track.className = 'wf-track';
    const bar = document.createElement('div'); bar.className = 'wf-bar ' + r.cls;
    bar.style.left = (Math.max(0, r.start) / max * 100) + '%';
    bar.style.width = (Math.max(0, r.end - Math.max(0, r.start)) / max * 100) + '%';
    const target = document.createElement('div'); target.className = 'wf-target'; target.style.left = (TARGET_MS / max * 100) + '%';
    track.appendChild(bar); track.appendChild(target);
    const ms = document.createElement('div'); ms.className = 'ms'; ms.textContent = Math.round(r.end - Math.max(0, r.start));
    row.append(name, track, ms); wf.appendChild(row);
  }
  const axis = document.createElement('div'); axis.className = 'wf-axis';
  axis.innerHTML = `<div>ms after you stopped talking</div><div class="ticks"><span>0</span><span>${Math.round(max / 2)}</span><span>${Math.round(max)}</span></div><div>dur</div>`;
  wf.appendChild(axis);
}

function renderStats() {
  const ms = [...S.metrics.values()];
  const col = (k) => ms.map((m) => m[k]).filter((v) => typeof v === 'number');
  const rows = [
    ['TTFAB end-to-end (client)', S.stats.e2e],
    ['First sound incl. acknowledgment (client)', col('client_e2e_first_sound_ms')],
    ['TTFAB server-side', col('ttfab_server_ms')],
    ['VAD end-of-turn wait', col('vad_endpoint_ms')],
    ['ASR finalize', col('asr_finalize_ms')],
    ['VLM first token', col('llm_ttft_ms')],
    ['TTS first audio', col('tts_ttfb_ms')],
    ['Speculative head start', col('speculative_head_start_ms')],
    ['Barge-in: detect → cancelled (server)', col('barge_cancel_ms')],
    ['Barge-in: detect → client stopped', col('barge_client_ack_ms')],
  ];
  let html = '<tr><th>metric</th><th>n</th><th>p50</th><th>p95</th><th>min</th></tr>';
  for (const [name, arr] of rows) {
    if (!arr.length) continue;
    html += `<tr><td>${name}</td><td>${arr.length}</td><td>${Math.round(pct(arr, 50))}</td><td>${Math.round(pct(arr, 95))}</td><td>${Math.round(Math.min(...arr))}</td></tr>`;
  }
  $('statsTable').innerHTML = html;
}

// -------------------------------------------------------------------- wiring
$('startBtn').onclick = () => (S.running ? stop() : start());
$('muteBtn').onclick = () => { S.muted = !S.muted; $('muteBtn').textContent = S.muted ? 'Unmute mic' : 'Mute mic'; };
$('textForm').onsubmit = (e) => {
  e.preventDefault();
  const text = $('textInput').value.trim();
  if (!text || !S.running) return;
  S.lastTextSentAt = performance.now(); // (sending while the bot talks also barges in, server-side)
  send({ type: 'text_input', text });
  $('textInput').value = '';
};
