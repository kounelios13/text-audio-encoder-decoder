class PCMStreamerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._bufferSize = 2048;
    this._buffer = new Float32Array(this._bufferSize);
    this._offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }
    const channel = input[0];
    let i = 0;
    while (i < channel.length) {
      const space = this._bufferSize - this._offset;
      const toCopy = Math.min(space, channel.length - i);
      this._buffer.set(channel.subarray(i, i + toCopy), this._offset);
      this._offset += toCopy;
      i += toCopy;

      if (this._offset >= this._bufferSize) {
        const out = this._buffer;
        this.port.postMessage(out.buffer, [out.buffer]);
        this._buffer = new Float32Array(this._bufferSize);
        this._offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-streamer", PCMStreamerProcessor);
