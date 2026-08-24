// offscreen.js - Manages WebRTC audio stream & 10s audio slicing pipeline
const BACKEND_AUDIO_URL = "http://localhost:8000/ingest/audio";
const SLICE_MS = 10000;

let mediaRecorder = null;
let audioStream = null;
let audioContext = null;
let chunkIndex = 0;

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "INIT_RECORDING") {
    startAudioRecording(message.streamId);
    sendResponse({ status: "recording_initialized" });
    return true;
  }

  if (message.type === "STOP_RECORDING") {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      // Wait for the recorder to actually stop (and flush its last chunk
      // via ondataavailable) before acknowledging, so background.js can
      // safely tear down this document without losing audio.
      mediaRecorder.addEventListener("stop", () => sendResponse({ status: "stopped" }), { once: true });
      mediaRecorder.stop();
    } else {
      sendResponse({ status: "stopped" });
    }
    return true; // Keep async channel open for the delayed sendResponse
  }

  return false;
});

async function startAudioRecording(streamId) {
  try {
    chunkIndex = 0;

    // Acquire tab audio stream using chromeMediaSourceId
    audioStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        mandatory: {
          chromeMediaSource: "tab",
          chromeMediaSourceId: streamId
        }
      },
      video: false
    });

    // Mirror audio to local speakers so the user can still hear tab playback
    audioContext = new AudioContext();
    const source = audioContext.createMediaStreamSource(audioStream);
    source.connect(audioContext.destination);
    if (audioContext.state === "suspended") {
      await audioContext.resume().catch(() => {});
    }

    // Pick supported WebM MIME type
    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "audio/webm";

    mediaRecorder = new MediaRecorder(audioStream, { mimeType });

    mediaRecorder.ondataavailable = async (event) => {
      if (event.data && event.data.size > 0) {
        // Deterministic slice start time (chunkIndex * 10s) instead of
        // wall-clock subtraction, which drifts under processing delays.
        const elapsedSec = chunkIndex * (SLICE_MS / 1000);
        chunkIndex += 1;
        await postAudioSlice(event.data, elapsedSec);
      }
    };

    mediaRecorder.onstop = () => {
      if (audioStream) {
        audioStream.getTracks().forEach((track) => track.stop());
      }
      if (audioContext && audioContext.state !== "closed") {
        audioContext.close();
      }
    };

    // Emit chunk every 10,000 ms (10 seconds)
    mediaRecorder.start(SLICE_MS);
    console.log("MediaRecorder started: slicing every 10s.");
  } catch (error) {
    console.error("Error initializing offscreen tab audio capture:", error);
  }
}

async function postAudioSlice(blob, timestampSec) {
  try {
    const formData = new FormData();
    formData.append("file", blob, `audio_${timestampSec}.webm`);
    formData.append("timestamp_sec", timestampSec.toString());

    const response = await fetch(BACKEND_AUDIO_URL, {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      console.warn(`Audio ingest failed with status: ${response.status}`);
    } else {
      const resData = await response.json();
      console.log("Ingested audio chunk:", resData);
    }
  } catch (err) {
    console.error("Failed to post audio slice to backend:", err);
  }
}