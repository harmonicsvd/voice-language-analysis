// AudioWorklet that runs on the audio rendering thread (not the main UI
// thread). It receives mic PCM frames, forwards them to the main thread
// unchanged, and posts each frame over the port as float32 PCM — this is
// what gets sent over the /stream WebSocket.
class AudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    const output = outputs[0];

    if (input.length === 0) return true;

    const channelData = input[0]; // First channel (Float32Array)
    const outputChannel = output[0];

    // Copy input to output so the worklet stays in the audio graph
    outputChannel.set(channelData);

    // Hand the frame to app.js, which forwards it to the WebSocket.
    // Transferable buffer = zero-copy, the array moves without cloning.
    const buffer = channelData.buffer;
    this.port.postMessage({ type: 'audioData', buffer }, [buffer]);

    return true; // keep the processor alive for the next frame
  }
}

registerProcessor('audio-processor', AudioProcessor);
