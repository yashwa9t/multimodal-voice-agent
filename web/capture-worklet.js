// Runs on the audio thread. Converts the microphone stream (usually 48 kHz,
// sometimes 44.1 kHz) to 16 kHz mono PCM16 and posts one 512-sample frame
// (32 ms) at a time to the main thread.
//
// Resampling is "integrate and dump": average the input samples that fall into
// each output sample period. The averaging is a cheap low-pass filter, which
// prevents aliasing, and it handles non-integer ratios such as 44.1k -> 16k.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = (options && options.processorOptions) || {};
    this.targetRate = o.targetRate || 16000;
    this.frameSize = o.frameSize || 512;
    this.ratio = sampleRate / this.targetRate; // `sampleRate` is a global in the worklet scope
    this.phase = 0;
    this.sum = 0;
    this.n = 0;
    this.buf = new Int16Array(this.frameSize);
    this.idx = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0]) return true;
    const channels = input.length;
    const len = input[0].length;
    for (let i = 0; i < len; i++) {
      let v = input[0][i];
      if (channels > 1) {
        let s = 0;
        for (let c = 0; c < channels; c++) s += input[c][i];
        v = s / channels;
      }
      this.sum += v;
      this.n++;
      this.phase += 1;
      if (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        let s = this.sum / this.n;
        this.sum = 0;
        this.n = 0;
        s = s < -1 ? -1 : s > 1 ? 1 : s;
        this.buf[this.idx++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.idx === this.frameSize) {
          this.port.postMessage(this.buf.buffer, [this.buf.buffer]);
          this.buf = new Int16Array(this.frameSize);
          this.idx = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor('capture-processor', CaptureProcessor);
