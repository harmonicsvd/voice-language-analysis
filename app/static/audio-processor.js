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
    
    // Copy input to output
    outputChannel.set(channelData);
    
    // Send PCM data to main thread
    const buffer = channelData.buffer;
    this.port.postMessage({ type: 'audioData', buffer }, [buffer]);
    
    return true;
  }
}

registerProcessor('audio-processor', AudioProcessor);
