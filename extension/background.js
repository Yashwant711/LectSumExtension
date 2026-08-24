// background.js - MV3 Service Worker orchestrating Offscreen audio capture and Side Panel

const OFFSCREEN_DOCUMENT_PATH = "offscreen.html";

// chrome.tabCapture requires the "activeTab" grant on the *specific* tab
// being captured. That grant is only created by a genuine "invoke the
// extension" gesture - clicking the toolbar action icon, a context menu
// item, or a command shortcut. Clicking a button inside the side panel
// itself does NOT grant activeTab (side panels persist across tab
// switches, so Chrome deliberately doesn't extend the grant from clicks
// inside them - see https://issues.chromium.org/issues/40926394).
//
// So we remember exactly which tab the icon was clicked on, and capture
// that tab specifically, rather than re-querying "whatever tab happens to
// be active" when the in-panel Start button is pressed later.
//
// IMPORTANT: this can't be a plain top-level variable. MV3 service
// workers are ephemeral - Chrome unloads them after ~30s of inactivity
// and restarts a fresh instance on the next event, silently resetting any
// in-memory state. Since there's normally more than 30s between "click
// the icon" and "click Start Capture in the panel", a plain variable gets
// wiped before it's ever used. chrome.storage.session persists across
// service worker restarts (and is cleared when the browser session ends).
const INVOKED_TAB_KEY = "invokedTab";

function originOf(url) {
  try {
    return new URL(url).origin;
  } catch {
    return null;
  }
}

async function setInvokedTab(tab) {
  await chrome.storage.session.set({
    [INVOKED_TAB_KEY]: { tabId: tab.id, origin: originOf(tab.url) }
  });
}

async function getInvokedTab() {
  const result = await chrome.storage.session.get(INVOKED_TAB_KEY);
  return result[INVOKED_TAB_KEY] ?? null;
}

async function clearInvokedTab(tabId) {
  const stored = await getInvokedTab();
  if (stored && stored.tabId === tabId) {
    await chrome.storage.session.remove(INVOKED_TAB_KEY);
  }
}

const RESTRICTED_URL_PATTERN = /^(chrome|chrome-extension|edge|about|devtools):/i;

function isRestrictedUrl(url) {
  if (!url) return true;
  return (
    RESTRICTED_URL_PATTERN.test(url) ||
    url.startsWith("https://chrome.google.com/webstore") ||
    url.startsWith("https://chromewebstore.google.com")
  );
}

function broadcastArmedTab(tab) {
  chrome.runtime
    .sendMessage({
      type: "ARMED_TAB_CHANGED",
      tab: tab ? { id: tab.id, title: tab.title, url: tab.url } : null
    })
    .catch(() => {
      // No listener (side panel not open) - fine, panel will query on load.
    });
}

// Open side panel immediately to preserve the synchronous user gesture context
chrome.action.onClicked.addListener((tab) => {
  if (!tab.id) return;

  // 1. Synchronously trigger the side panel open call
  chrome.sidePanel.open({ tabId: tab.id }).catch((err) => {
    console.error("Failed to open side panel:", err);
  });

  // 2. Perform async state operations independently
  setInvokedTab(tab).then(() => {
    broadcastArmedTab(tab);
  });
});

// activeTab is only revoked on a genuine cross-origin navigation - per
// Chrome's documented semantics, navigating within the SAME origin (e.g.
// https://example.com -> https://example.com/foo) keeps the grant.
// chrome.tabs.onUpdated fires changeInfo.url for same-origin client-side
// route/history-API changes too (extremely common on the kind of pages
// this extension targets - YouTube switching videos, Meet/Zoom web
// clients, any SPA), so clearing on *any* url change - as an earlier
// version of this file did - wiped the stored tab within moments of the
// icon click, well before Start Capture could ever be pressed. Only
// clear when the origin actually changes.
chrome.tabs.onUpdated.addListener(async (tabId, changeInfo) => {
  if (!changeInfo.url) return;
  const stored = await getInvokedTab();
  if (!stored || stored.tabId !== tabId) return;
  const newOrigin = originOf(changeInfo.url);
  if (newOrigin && stored.origin && newOrigin !== stored.origin) {
    await chrome.storage.session.remove(INVOKED_TAB_KEY);
    broadcastArmedTab(null);
  }
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  const stored = await getInvokedTab();
  if (stored && stored.tabId === tabId) {
    await clearInvokedTab(tabId);
    broadcastArmedTab(null);
  }
});


async function setupOffscreenDocument() {
  const hasDoc = await chrome.offscreen.hasDocument();
  if (!hasDoc) {
    await chrome.offscreen.createDocument({
      url: OFFSCREEN_DOCUMENT_PATH,
      reasons: [chrome.offscreen.Reason.USER_MEDIA],
      justification: "Recording tab audio stream for real-time Whisper transcription"
    });
  }
}

async function teardownOffscreenDocument() {
  const hasDoc = await chrome.offscreen.hasDocument();
  if (hasDoc) {
    await chrome.offscreen.closeDocument();
  }
}

/**
 * Asks the offscreen document to stop its MediaRecorder gracefully so the
 * final in-flight audio chunk is flushed via ondataavailable before we
 * tear the document down. Resolves even if the offscreen doc is missing
 * or doesn't respond (e.g. it was never started).
 */
function requestOffscreenStop() {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage({ type: "STOP_RECORDING" }, () => {
      // Swallow "no receiving end" errors - offscreen doc may not exist.
      if (chrome.runtime.lastError) {
        console.warn("STOP_RECORDING ack error:", chrome.runtime.lastError.message);
      }
      resolve();
    });
  });
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "GET_ARMED_TAB") {
    (async () => {
      const stored = await getInvokedTab();
      if (!stored) {
        sendResponse({ tab: null });
        return;
      }
      const tab = await chrome.tabs.get(stored.tabId).catch(() => null);
      sendResponse({ tab: tab ? { id: tab.id, title: tab.title, url: tab.url } : null });
    })();
    return true;
  }

  if (message.type === "START_CAPTURE") {
    (async () => {
      try {
        const stored = await getInvokedTab();

        if (!stored) {
          sendResponse({
            status: "error",
            message: "Click the extension's toolbar icon on the tab you want to capture, then press Start Capture."
          });
          return;
        }

        const tab = await chrome.tabs.get(stored.tabId).catch(() => null);

        if (!tab) {
          await chrome.storage.session.remove(INVOKED_TAB_KEY);
          sendResponse({
            status: "error",
            message: "That tab was closed. Click the extension icon on the tab you want to capture, then try again."
          });
          return;
        }

        if (isRestrictedUrl(tab.url)) {
          sendResponse({
            status: "error",
            message: "Chrome system pages (chrome://, the Web Store, etc.) can't be captured. Open a regular webpage, click the extension icon there, then press Start Capture."
          });
          return;
        }

        // Generate streamId using targetTabId
        const streamId = await chrome.tabCapture.getMediaStreamId({
          targetTabId: tab.id
        });

        if (!streamId) {
          sendResponse({ status: "error", message: "Failed to obtain tab stream ID" });
          return;
        }

        await setupOffscreenDocument();

        // Pass streamId to offscreen worker
        chrome.runtime.sendMessage({
          type: "INIT_RECORDING",
          streamId: streamId,
          tabId: tab.id
        });

        sendResponse({ status: "capturing", tabId: tab.id });
      } catch (err) {
        console.error("Tab capture error:", err);
        // This is almost always the activeTab grant having been lost
        // (e.g. the tab navigated). Give an actionable message instead of
        // the raw Chrome error text.
        const friendly = /activeTab|has not been invoked/i.test(err.message)
          ? "Permission expired for that tab (it may have navigated). Click the extension icon on the tab you want to capture, then press Start Capture again."
          : err.message;
        sendResponse({ status: "error", message: friendly });
      }
    })();
    return true; // Keep async channel open
  }

  if (message.type === "STOP_CAPTURE") {
    (async () => {
      try {
        // Let the recorder flush its final chunk before we kill the document.
        await requestOffscreenStop();
        await teardownOffscreenDocument();
        sendResponse({ status: "stopped" });
      } catch (err) {
        sendResponse({ status: "error", message: err.message });
      }
    })();
    return true;
  }
});