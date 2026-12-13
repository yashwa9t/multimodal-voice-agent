// Runs on the audio thread. Plays queued PCM chunks back to back, with no gaps
// and no scheduling on the main thread. `flush` empties the queue at the next
// render quantum (128 samples, about 5 ms), which is how barge-in silences the bot.
// An acknowledgment clip is cut short the moment the real answer arrives.
//
// Messages to the main thread:
//   {type:'started', turn, ack}  first sample of a new turn reached the output
//   {type:'content', turn}  first sample of the real answer (not the acknowledgment clip)
//   {type:'drained', turn}  queue ran empty
//   {type:'stopped', turn, played, wasPlaying}  reply to a flush
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.cur = null;
    this.pos = 0;
    this.turn = -1;
    this.playing = false;
    this.played = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'chunk') {
        if (!m.ack) this.cutAck(m.turn);
        this.queue.push({ turn: m.turn, data: m.data, ack: !!m.ack });
      } else if (m.type === 'flush') {
        const wasPlaying = this.playing || this.queue.length > 0;
        this.queue = [];
        this.cur = null;
        this.pos = 0;
        this.playing = false;
        this.port.postMessage({ type: 'stopped', turn: this.turn, played: this.played, wasPlaying });
      }
    };
  }

  // The real answer arrived: drop any "Hmm." still waiting and fade out the one
  // playing within ~10 ms, so the acknowledgment never delays the answer.
  cutAck(turn) {
    this.queue = this.queue.filter((q) => !(q.ack && q.turn === turn));
    if (this.cur && this.cur.ack && this.cur.turn === turn) {
      const rest = this.cur.data.subarray(this.pos, this.pos + Math.round(sampleRate * 0.01));
      const faded = new Float32Array(rest.length);
      for (let k = 0; k < rest.length; k++) faded[k] = rest[k] * (1 - (k + 1) / rest.length);
      this.cur = { turn, data: faded, ack: true };
      this.pos = 0;
    }
  }

  process(inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length) {
      if (!this.cur) {
        this.cur = this.queue.shift() || null;
        this.pos = 0;
        if (!this.cur) break;
        if (this.cur.turn !== this.turn) {
          this.turn = this.cur.turn;
          this.played = 0;
          this.contentStarted = false;
          this.port.postMessage({ type: 'started', turn: this.turn, ack: this.cur.ack });
        }
        if (!this.cur.ack && !this.contentStarted) {
          // first sample of the real answer (after any acknowledgment clip)
          this.contentStarted = true;
          this.port.postMessage({ type: 'content', turn: this.turn });
        }
        this.playing = true;
      }
      const n = Math.min(out.length - i, this.cur.data.length - this.pos);
      out.set(this.cur.data.subarray(this.pos, this.pos + n), i);
      i += n;
      this.pos += n;
      this.played += n;
      if (this.pos >= this.cur.data.length) this.cur = null;
    }
    if (i < out.length) {
      out.fill(0, i);
      if (this.playing && !this.cur && this.queue.length === 0) {
        this.playing = false;
        this.port.postMessage({ type: 'drained', turn: this.turn, played: this.played });
      }
    }
    // copy to any extra output channels
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(out);
    return true;
  }
}

registerProcessor('playback-processor', PlaybackProcessor);
