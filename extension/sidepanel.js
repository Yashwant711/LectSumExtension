// sidepanel.js - Real-time screen OCR loop, SSE stream consumer, and video seeking logic
const BACKEND_FRAME_URL = "http://localhost:8000/ingest/frame";
const BACKEND_QUERY_URL = "http://localhost:8000/query/stream";

const armedStatus = document.getElementById("armed-status");

function renderArmedStatus(tab) {
  if (!armedStatus) {
    // Stale panel document from before this element existed - reload the
    // side panel (close it and reopen from the toolbar icon) to pick up
    // the current HTML. Don't throw; just skip the UI update.
    console.warn("[Copilot] #armed-status not found - side panel HTML may be stale, reopen the panel.");
    return;
  }
  if (tab) {
    const label = tab.title || tab.url || `Tab ${tab.id}`;
    armedStatus.textContent = `Armed: ready to capture "${label}"`;
    armedStatus.style.color = "var(--accent-green)";
  } else {
    armedStatus.textContent = "Not armed — click the extension's toolbar icon on the tab you want to capture (opening this panel via the side panel switcher does not arm it).";
    armedStatus.style.color = "var(--text-secondary)";
  }
}

function refreshArmedStatus() {
  chrome.runtime.sendMessage({ type: "GET_ARMED_TAB" }, (response) => {
    if (chrome.runtime.lastError) return;
    renderArmedStatus(response?.tab || null);
  });
}

chrome.runtime.onMessage.addListener((message) => {
  if (message.type === "ARMED_TAB_CHANGED") {
    renderArmedStatus(message.tab || null);
  }
});

refreshArmedStatus();

let frameCaptureInterval = null;
let sessionStartTime = null;
let isCapturing = false;

const btnStart = document.getElementById("btn-start");
const btnStop = document.getElementById("btn-stop");
const statusIndicator = document.getElementById("status-indicator");
const statusText = document.getElementById("status-text");
const chatContainer = document.getElementById("chat-container");
const queryInput = document.getElementById("query-input");
const btnSend = document.getElementById("btn-send");

function parseSimpleMarkdown(md) {
  if (!md) return "";
  let html = md
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

  html = html.replace(/\*\*\*(.*?)\*\*\*/g, "<strong><em>$1</em></strong>");
  html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\*(.*?)\*/g, "<em>$1</em>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

  const paragraphs = html.split(/\n\n+/);
  return paragraphs
    .map(p => {
      const trimmed = p.trim();
      if (!trimmed) return "";
      if (trimmed.startsWith("* ") || trimmed.startsWith("- ")) {
        const items = trimmed.split(/\n[\*\-]\s+/).map(item => `<li>${item.replace(/^[\*\-]\s+/, "")}</li>`).join("");
        return `<ul>${items}</ul>`;
      }
      return `<p>${trimmed.replace(/\n/g, "<br>")}</p>`;
    })
    .join("");
}

function dataURItoBlob(dataURI) {
  const byteString = atob(dataURI.split(",")[1]);
  const mimeString = dataURI.split(",")[0].split(":")[1].split(";")[0];
  const ab = new ArrayBuffer(byteString.length);
  const ia = new Uint8Array(ab);
  for (let i = 0; i < byteString.length; i++) {
    ia[i] = byteString.charCodeAt(i);
  }
  return new Blob([ab], { type: mimeString });
}

async function captureAndSendFrame() {
  if (!isCapturing) return;

  try {
    const elapsedSec = Math.max(0, Math.floor((Date.now() - sessionStartTime) / 1000));

    chrome.tabs.captureVisibleTab(null, { format: "jpeg", quality: 60 }, async (dataUrl) => {
      if (chrome.runtime.lastError || !dataUrl) {
        return;
      }

      const frameBlob = dataURItoBlob(dataUrl);
      const formData = new FormData();
      formData.append("file", frameBlob, `frame_${elapsedSec}.jpg`);
      formData.append("timestamp_sec", elapsedSec.toString());

      try {
        const response = await fetch(BACKEND_FRAME_URL, {
          method: "POST",
          body: formData
        });
        const result = await response.json();
        if (result.status === "indexed") {
          console.log(`[OCR Indexed @ ${result.formatted_time}]:`, result.ocr_text);
        }
      } catch (err) {
        console.error("Frame ingestion failed:", err);
      }
    });
  } catch (error) {
    console.error("Frame capture loop error:", error);
  }
}

function parseTimestampToSeconds(tsStr) {
  const parts = tsStr.split(":").map(Number);
  if (parts.length === 2) {
    return parts[0] * 60 + parts[1];
  } else if (parts.length === 3) {
    return parts[0] * 3600 + parts[1] * 60 + parts[2];
  }
  return 0;
}

async function seekActiveTabVideo(targetSeconds) {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab || !tab.id) return;

    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: (sec) => {
        const ytPlayer = document.getElementById("movie_player");
        if (ytPlayer && typeof ytPlayer.seekTo === "function") {
          ytPlayer.seekTo(sec, true);
          if (typeof ytPlayer.playVideo === "function") ytPlayer.playVideo();
          return;
        }

        const video = document.querySelector("video");
        if (video) {
          video.currentTime = sec;
          video.play().catch(() => {});
        }
      },
      args: [targetSeconds]
    });
  } catch (err) {
    console.error("Failed to execute seek script:", err);
  }
}

function renderTimestampPills(htmlContent) {
  const regex = /\[(\d{1,2}:\d{2})\]/g;
  return htmlContent.replace(regex, (match, timeStr) => {
    const totalSec = parseTimestampToSeconds(timeStr);
    return `<button class="time-tag" data-sec="${totalSec}">▶ ${match}</button>`;
  });
}

function appendMessage(role, initialText = "") {
  const msgWrapper = document.createElement("div");
  msgWrapper.className = `msg msg-${role}`;

  const bodyEl = document.createElement("div");
  bodyEl.className = "msg-body";
  if (role === "user") {
    bodyEl.textContent = initialText;
  } else {
    bodyEl.innerHTML = initialText ? renderTimestampPills(parseSimpleMarkdown(initialText)) : "";
  }

  msgWrapper.appendChild(bodyEl);
  chatContainer.appendChild(msgWrapper);
  chatContainer.scrollTop = chatContainer.scrollHeight;
  return bodyEl;
}

async function handleQueryStream() {
  const query = queryInput.value.trim();
  if (!query) return;

  queryInput.value = "";
  btnSend.disabled = true;
  appendMessage("user", query);

  const assistantBodyEl = appendMessage("assistant", "");
  assistantBodyEl.innerHTML = "<p style='color: var(--text-secondary);'>Retrieving context & generating answer...</p>";

  let accumulatedMarkdown = "";

  try {
    const response = await fetch(BACKEND_QUERY_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: query, top_k: 5 })
    });

    if (!response.ok) {
      assistantBodyEl.innerHTML = `<p style="color: var(--accent-red)">Error: HTTP ${response.status}</p>`;
      btnSend.disabled = false;
      return;
    }

    assistantBodyEl.innerHTML = "";
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop();

      for (const eventStr of events) {
        if (eventStr.startsWith("data: ")) {
          const rawJson = eventStr.replace("data: ", "").trim();
          if (!rawJson) continue;

          try {
            const data = JSON.parse(rawJson);

            if (data.token) {
              accumulatedMarkdown += data.token;
              const formattedHtml = parseSimpleMarkdown(accumulatedMarkdown);
              assistantBodyEl.innerHTML = renderTimestampPills(formattedHtml);
              chatContainer.scrollTop = chatContainer.scrollHeight;
            } else if (data.error) {
              accumulatedMarkdown += `\n**Error**: ${data.error}\n`;
              const formattedHtml = parseSimpleMarkdown(accumulatedMarkdown);
              assistantBodyEl.innerHTML = renderTimestampPills(formattedHtml);
            }
          } catch (e) {
            console.error("SSE JSON parsing error:", e);
          }
        }
      }
    }
  } catch (err) {
    assistantBodyEl.innerHTML = `<p style="color: var(--accent-red)">Connection error: ${err.message}</p>`;
  } finally {
    btnSend.disabled = false;
  }
}

chatContainer.addEventListener("click", (e) => {
  const pill = e.target.closest(".time-tag");
  if (pill) {
    e.preventDefault();
    const sec = parseInt(pill.getAttribute("data-sec"), 10);
    if (!isNaN(sec)) {
      seekActiveTabVideo(sec);
    }
  }
});

btnSend.addEventListener("click", handleQueryStream);
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") handleQueryStream();
});

btnStart.addEventListener("click", () => {
  btnStart.disabled = true;

  chrome.runtime.sendMessage({ type: "START_CAPTURE" }, (response) => {
    if (response && response.status === "capturing") {
      isCapturing = true;
      sessionStartTime = Date.now();

      btnStop.disabled = false;
      statusIndicator.classList.add("active");
      statusText.textContent = "Live";

      frameCaptureInterval = setInterval(captureAndSendFrame, 5000);
      captureAndSendFrame();
      console.log("[Copilot] Capture started.");
    } else {
      btnStart.disabled = false;
      alert("Failed to start tab capture: " + (response?.message || "Unknown error"));
    }
  });
});

btnStop.addEventListener("click", () => {
  btnStop.disabled = true;

  if (frameCaptureInterval) {
    clearInterval(frameCaptureInterval);
    frameCaptureInterval = null;
  }
  isCapturing = false;

  chrome.runtime.sendMessage({ type: "STOP_CAPTURE" }, () => {
    btnStart.disabled = false;
    statusIndicator.classList.remove("active");
    statusText.textContent = "Idle";
    console.log("[Copilot] Capture stopped.");
  });
});