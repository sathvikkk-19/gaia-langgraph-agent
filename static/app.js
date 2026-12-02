"use strict";

const PIPELINE_NODES = ["planner", "executor", "tools", "verifier"];

const els = {
  modelPill: document.getElementById("model-pill"),
  modelDot: document.getElementById("model-dot"),
  themeToggleBtn: document.getElementById("theme-toggle-btn"),
  openRagBtn: document.getElementById("open-rag-btn"),
  ragDialog: document.getElementById("rag-dialog"),
  ragForm: document.getElementById("rag-form"),
  ragFilesInput: document.getElementById("rag-files-input"),
  ragClearBtn: document.getElementById("rag-clear-btn"),
  ragStatus: document.getElementById("rag-status"),

  solveForm: document.getElementById("solve-form"),
  questionInput: document.getElementById("question-input"),
  fileInput: document.getElementById("file-input"),
  dropzone: document.getElementById("dropzone"),
  attachedBadge: document.getElementById("attached-badge"),
  attachedName: document.getElementById("attached-name"),
  clearFileBtn: document.getElementById("clear-file-btn"),
  exactModeInput: document.getElementById("exact-mode-input"),
  threadIdInput: document.getElementById("thread-id-input"),
  runBtn: document.getElementById("run-btn"),
  gaiaRandomBtn: document.getElementById("gaia-random-btn"),

  liveActivity: document.getElementById("live-activity"),
  runStatus: document.getElementById("run-status"),
  liveTimer: document.getElementById("live-timer"),
  finalAnswer: document.getElementById("final-answer"),
  copyAnswerBtn: document.getElementById("copy-answer-btn"),
  traceFeed: document.getElementById("trace-feed"),
  threadBadge: document.getElementById("thread-badge"),
  metricSteps: document.getElementById("metric-steps"),
  metricTools: document.getElementById("metric-tools"),
  metricLatency: document.getElementById("metric-latency"),
  evalSourceBadge: document.getElementById("eval-source-badge"),
  evalStats: document.getElementById("eval-stats"),
  hostBadge: document.getElementById("host-badge"),
};

let serverAttachedPath = "";
let timerHandle = null;
let runStartMs = 0;

function startLiveTimer() {
  stopLiveTimer();
  runStartMs = performance.now();
  els.liveActivity.dataset.running = "true";
  els.liveTimer.textContent = "0.0s";
  timerHandle = window.setInterval(() => {
    const elapsed = (performance.now() - runStartMs) / 1000;
    els.liveTimer.textContent = `${elapsed.toFixed(1)}s`;
  }, 100);
}

function stopLiveTimer(finalSec) {
  const wasRunning = timerHandle !== null;
  if (wasRunning) {
    clearInterval(timerHandle);
    timerHandle = null;
  }
  els.liveActivity.dataset.running = "false";
  if (typeof finalSec === "number") {
    els.liveTimer.textContent = `${finalSec.toFixed(2)}s`;
  } else if (wasRunning && runStartMs > 0) {
    const elapsed = (performance.now() - runStartMs) / 1000;
    els.liveTimer.textContent = `${elapsed.toFixed(1)}s`;
  }
}

function setPipelineNode(name, state, badgeText) {
  const node = document.getElementById(`node-${name}`);
  if (!node) return;
  node.dataset.state = state;
  const badge = node.querySelector(".node-badge");
  if (badge) badge.textContent = badgeText;
}

function resetPipeline() {
  for (const name of PIPELINE_NODES) {
    setPipelineNode(name, "idle", "Idle");
  }
  for (const pill of document.querySelectorAll(".tool-pill")) {
    pill.dataset.used = "false";
  }
  els.metricSteps.textContent = "0";
  els.metricTools.textContent = "0";
  els.metricLatency.textContent = "--";
}

function markToolUsed(toolName) {
  const pill = document.querySelector(`.tool-pill[data-tool="${CSS.escape(toolName)}"]`);
  if (pill) pill.dataset.used = "true";
}

function appendTraceCard(nodeClass, title, body) {
  const empty = els.traceFeed.querySelector(".empty-trace");
  if (empty) empty.remove();

  const card = document.createElement("article");
  card.className = `trace-item ${nodeClass}`;

  const heading = document.createElement("div");
  heading.className = "trace-item-title";
  heading.textContent = title;

  const content = document.createElement("pre");
  content.className = "trace-item-body";
  content.textContent = body;

  card.append(heading, content);
  els.traceFeed.appendChild(card);
  els.traceFeed.scrollTop = els.traceFeed.scrollHeight;
}

function updateAttachmentDisplay(name) {
  if (!name) {
    els.attachedBadge.hidden = true;
    els.attachedName.textContent = "";
    return;
  }
  els.attachedName.textContent = `Attached: ${name}`;
  els.attachedBadge.hidden = false;
}

function initThemeToggle() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const mq = window.matchMedia("(prefers-color-scheme: dark)");

  function getRenderedScheme() {
    if (meta.content === "dark" || meta.content === "light") return meta.content;
    return mq.matches ? "dark" : "light";
  }

  els.themeToggleBtn.addEventListener("click", () => {
    const target = getRenderedScheme() === "dark" ? "light" : "dark";
    const system = mq.matches ? "dark" : "light";
    try {
      if (target === system) {
        localStorage.removeItem("color-scheme");
        meta.content = "light dark";
      } else {
        localStorage.setItem("color-scheme", target);
        meta.content = target;
      }
    } catch (_) {
      meta.content = target;
    }
  });

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") {
      meta.content = e.newValue === "dark" || e.newValue === "light" ? e.newValue : "light dark";
    }
  });
}

function initDialogPolyfills() {
  els.openRagBtn.addEventListener("click", () => els.ragDialog.showModal());

  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    els.ragDialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e, els.ragDialog);
    });
    els.ragDialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e, els.ragDialog)) els.ragDialog.close();
    });
  }
}

async function loadHealthAndEval() {
  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const data = await res.json();
      const keyState = data.api_key_configured ? "Ready" : "Key Missing";
      els.modelPill.textContent = `${data.gemini_model} (${keyState})`;
      if (!data.api_key_configured && els.modelDot) {
        els.modelDot.style.background = "var(--warn)";
      }
      if (els.hostBadge && data.custom_domain) {
        els.hostBadge.textContent = `Domain: ${data.custom_domain}`;
      }
    }
  } catch (_) {
    els.modelPill.textContent = "Server offline";
    if (els.modelDot) els.modelDot.style.background = "var(--err)";
  }

  try {
    const res = await fetch("/api/eval/latest");
    if (!res.ok) return;
    const data = await res.json();
    if (!data.summary) return;
    els.evalSourceBadge.textContent = `${data.source} (${data.model})`;
    els.evalStats.replaceChildren();
    const metrics = [
      ["Tasks", String(data.summary.total)],
      ["Strict Acc", `${(data.summary.strict_accuracy * 100).toFixed(0)}%`],
      ["Avg Latency", `${data.summary.avg_latency_sec}s`],
      ["Avg Tools", String(data.summary.avg_tool_calls)],
    ];
    for (const [label, value] of metrics) {
      const card = document.createElement("div");
      card.className = "eval-kpi";
      const labelEl = document.createElement("span");
      labelEl.textContent = label;
      const valEl = document.createElement("strong");
      valEl.textContent = value;
      card.append(labelEl, valEl);
      els.evalStats.appendChild(card);
    }
  } catch (_) {}
}

function handleStreamEvent(eventName, data) {
  if (eventName === "run_started") {
    els.threadBadge.textContent = `Thread: ${data.thread_id}`;
    setPipelineNode("planner", "active", "Planning");
    return;
  }

  if (eventName === "node_update") {
    const node = data.node;
    els.metricSteps.textContent = String(data.steps_total ?? 0);
    els.metricTools.textContent = String((data.tool_calls_total || []).length);

    if (node === "planner") {
      setPipelineNode("planner", "done", "Done");
      setPipelineNode("executor", "active", "Thinking");
      appendTraceCard("node-planner", "1. Planner (Structured TaskPlan)", data.plan || "");
    } else if (node === "executor") {
      if (data.kind === "tool_calls") {
        setPipelineNode("executor", "done", "Delegated");
        setPipelineNode("tools", "active", "Running");
        const lines = (data.calls || []).map((c) => {
          markToolUsed(c.name);
          return `${c.name}(${JSON.stringify(c.args)})`;
        });
        appendTraceCard("node-executor", `2. Executor -> Tool Calls (Step ${data.step_count})`, lines.join("\n"));
      } else {
        setPipelineNode("executor", "done", "Drafted");
        setPipelineNode("verifier", "active", "Verifying");
        appendTraceCard("node-executor", `2. Executor Draft (Step ${data.step_count})`, data.draft || "");
      }
    } else if (node === "tools") {
      setPipelineNode("tools", "done", "Complete");
      setPipelineNode("executor", "active", "Synthesizing");
      const lines = (data.outputs || []).map((o) => {
        markToolUsed(o.name);
        return `[${o.name}]\n${o.output}`;
      });
      appendTraceCard("node-tools", "3. Tool Outputs", lines.join("\n\n"));
    } else if (node === "verifier") {
      setPipelineNode("verifier", "done", "Verified");
      els.finalAnswer.textContent = data.final_answer || "UNKNOWN";
      els.copyAnswerBtn.disabled = !data.final_answer;
      appendTraceCard("node-verifier", "4. Verifier (Final Answer)", data.final_answer || "UNKNOWN");
    }
    return;
  }

  if (eventName === "complete") {
    stopLiveTimer(data.latency_sec);
    els.metricSteps.textContent = String(data.steps ?? 0);
    els.metricTools.textContent = String((data.tool_calls || []).length);
    els.metricLatency.textContent = `${data.latency_sec}s`;
    els.finalAnswer.textContent = data.answer || "UNKNOWN";
    els.copyAnswerBtn.disabled = !data.answer;
    els.runStatus.textContent = "Completed";
    return;
  }

  if (eventName === "error") {
    stopLiveTimer();
    els.runStatus.textContent = "Error";
    setPipelineNode("executor", "error", "Error");
    appendTraceCard("node-error", "Execution Error", data.message || "Unknown error");
  }
}

async function runSolveStream(e) {
  e.preventDefault();
  const question = els.questionInput.value.trim();
  if (!question) return;

  resetPipeline();
  els.traceFeed.replaceChildren();
  els.finalAnswer.textContent = "Running LangGraph workflow...";
  els.copyAnswerBtn.disabled = true;
  els.runBtn.disabled = true;
  els.runStatus.textContent = "Running";
  startLiveTimer();

  const formData = new FormData();
  formData.append("question", question);
  formData.append("exact_mode", String(els.exactModeInput.checked));
  formData.append("thread_id", els.threadIdInput.value.trim() || "web-session-1");
  if (els.fileInput.files.length > 0) {
    formData.append("file", els.fileInput.files[0]);
  } else if (serverAttachedPath) {
    formData.append("attached_path", serverAttachedPath);
  }

  try {
    const resp = await fetch("/api/solve/stream", {
      method: "POST",
      body: formData,
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIndex;
      while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, sepIndex).trim();
        buffer = buffer.slice(sepIndex + 2);
        if (!frame) continue;

        let eventName = "message";
        let payloadRaw = "{}";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) payloadRaw = line.slice(5).trim();
        }
        try {
          handleStreamEvent(eventName, JSON.parse(payloadRaw));
        } catch (_) {}
      }
    }
  } catch (err) {
    handleStreamEvent("error", { message: String(err) });
  } finally {
    stopLiveTimer();
    els.runBtn.disabled = false;
  }
}

function wireEvents() {
  for (const btn of document.querySelectorAll(".preset-card")) {
    btn.addEventListener("click", () => {
      els.questionInput.value = btn.dataset.prompt || "";
      els.questionInput.focus();
    });
  }

  els.questionInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      els.solveForm.requestSubmit();
    }
  });

  els.fileInput.addEventListener("change", () => {
    serverAttachedPath = "";
    const file = els.fileInput.files[0];
    updateAttachmentDisplay(file ? file.name : "");
  });

  els.clearFileBtn.addEventListener("click", () => {
    els.fileInput.value = "";
    serverAttachedPath = "";
    updateAttachmentDisplay("");
  });

  ["dragenter", "dragover"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
    });
  });

  els.dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      els.fileInput.files = files;
      serverAttachedPath = "";
      updateAttachmentDisplay(files[0].name);
    }
  });

  els.solveForm.addEventListener("submit", runSolveStream);

  els.gaiaRandomBtn.addEventListener("click", async () => {
    els.gaiaRandomBtn.disabled = true;
    els.runStatus.textContent = "Fetching GAIA task...";
    try {
      const res = await fetch("/api/gaia/random");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      els.questionInput.value = data.question || "";
      els.threadIdInput.value = `gaia-${data.task_id}`;
      els.fileInput.value = "";
      serverAttachedPath = data.attached_file || "";
      updateAttachmentDisplay(data.file_name || "");
      els.runStatus.textContent = "GAIA Task Loaded";
    } catch (err) {
      els.runStatus.textContent = "GAIA Load Failed";
      appendTraceCard("node-error", "GAIA Fetch Error", String(err));
    } finally {
      els.gaiaRandomBtn.disabled = false;
    }
  });

  els.copyAnswerBtn.addEventListener("click", async () => {
    const text = els.finalAnswer.textContent || "";
    if (!text) return;
    await navigator.clipboard.writeText(text);
    els.copyAnswerBtn.textContent = "Copied";
    setTimeout(() => {
      els.copyAnswerBtn.textContent = "Copy";
    }, 1400);
  });

  els.ragForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const files = els.ragFilesInput.files;
    if (!files || files.length === 0) {
      els.ragStatus.textContent = "Please select one or more documents first.";
      return;
    }
    const fd = new FormData();
    for (const file of files) fd.append("files", file);
    els.ragStatus.textContent = "Indexing documents with Hugging Face embeddings...";
    try {
      const res = await fetch("/api/rag/index", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      els.ragStatus.textContent = `Indexed ${data.chunks} chunk(s) from: ${(data.files || []).join(", ")}`;
    } catch (err) {
      els.ragStatus.textContent = `Indexing failed: ${err}`;
    }
  });

  els.ragClearBtn.addEventListener("click", async () => {
    const res = await fetch("/api/rag/clear", { method: "POST" });
    els.ragStatus.textContent = res.ok ? "Cleared local FAISS index." : "Failed to clear index.";
  });
}

initThemeToggle();
initDialogPolyfills();
wireEvents();
loadHealthAndEval();
