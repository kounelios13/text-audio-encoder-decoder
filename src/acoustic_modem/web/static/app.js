(() => {
  const listenProfile = document.getElementById("listen-profile");
  const sendProfile = document.getElementById("send-profile");
  const chatProfile = document.getElementById("chat-profile");
  const chatName = document.getElementById("chat-name");
  const chatPassphrase = document.getElementById("chat-passphrase");
  const btnChatToggle = document.getElementById("btn-chat-toggle");
  const chatState = document.getElementById("chat-state");
  const chatFeed = document.getElementById("chat-feed");
  const chatInput = document.getElementById("chat-input");
  const btnChatSend = document.getElementById("btn-chat-send");
  const listenDevice = document.getElementById("listen-device");
  const sendDevice = document.getElementById("send-device");
  const btnRefreshDevicesListen = document.getElementById("btn-refresh-devices-listen");
  const btnRefreshDevicesSend = document.getElementById("btn-refresh-devices-send");
  const listenPassphrase = document.getElementById("listen-passphrase");
  const sendPassphrase = document.getElementById("send-passphrase");
  const listenSave = document.getElementById("listen-save");
  const listenArq = document.getElementById("listen-arq");
  const btnListen = document.getElementById("btn-listen");
  const listenState = document.getElementById("listen-state");
  const micDbfs = document.getElementById("mic-dbfs");
  const micMeterFill = document.getElementById("mic-meter-fill");
  const chunkProgressWrap = document.getElementById("chunk-progress-wrap");
  const chunkProgressLabel = document.getElementById("chunk-progress-label");
  const chunkProgressFill = document.getElementById("chunk-progress-fill");
  const listenLog = document.getElementById("listen-log");
  const inboxList = document.getElementById("inbox-list");
  const btnRefreshInbox = document.getElementById("btn-refresh-inbox");
  const transfersList = document.getElementById("transfers-list");
  const btnRefreshTransfers = document.getElementById("btn-refresh-transfers");
  const wavUploadInput = document.getElementById("wav-upload-input");
  const wavUploadStatus = document.getElementById("wav-upload-status");

  const sendText = document.getElementById("send-text");
  const sendRepeat = document.getElementById("send-repeat");
  const selectedFileBanner = document.getElementById("selected-file-banner");
  const selectedFileLabel = document.getElementById("selected-file-label");
  const btnClearFile = document.getElementById("btn-clear-file");
  const byteCounter = document.getElementById("byte-counter");
  const sendFileInput = document.getElementById("send-file-input");
  const btnPlayAudio = document.getElementById("btn-play-audio");
  const btnDownloadWav = document.getElementById("btn-download-wav");
  const sendStatus = document.getElementById("send-status");

  let maxTransferBytes = 65536;
  let selectedFile = null;
  let isListening = false;
  let ws = null;
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let processorNode = null;
  let activeAudioEl = null;
  let activeAudioUrl = null;

  // --- Tabs ---
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  function appendLog(text, cls = "") {
    const line = document.createElement("div");
    const ts = new Date().toLocaleTimeString();
    line.textContent = `[${ts}] ${text}`;
    if (cls) line.className = cls;
    listenLog.appendChild(line);
    listenLog.scrollTop = listenLog.scrollHeight;
  }

  function setPill(el, text, cls) {
    el.textContent = text;
    el.className = `pill ${cls}`;
  }

  // --- Load audio input/output devices ---
  async function loadAudioDevices(requestPermission = false) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
      return;
    }
    if (requestPermission && navigator.mediaDevices.getUserMedia) {
      try {
        const tmp = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
        tmp.getTracks().forEach((t) => t.stop());
      } catch (_) {
        // User denied permission; continue with whatever enumerateDevices exposes
      }
    }

    const devices = await navigator.mediaDevices.enumerateDevices();
    const prevIn = listenDevice.value;
    const prevOut = sendDevice.value;

    listenDevice.innerHTML = '<option value="">System Default Microphone</option>';
    sendDevice.innerHTML = '<option value="">System Default Speaker</option>';

    let inIdx = 1;
    let outIdx = 1;
    for (const dev of devices) {
      if (dev.kind === "audioinput") {
        const opt = document.createElement("option");
        opt.value = dev.deviceId;
        opt.textContent = dev.label || `Microphone ${inIdx++}`;
        if (dev.deviceId === prevIn) opt.selected = true;
        listenDevice.appendChild(opt);
      } else if (dev.kind === "audiooutput") {
        const opt = document.createElement("option");
        opt.value = dev.deviceId;
        opt.textContent = dev.label || `Speaker ${outIdx++}`;
        if (dev.deviceId === prevOut) opt.selected = true;
        sendDevice.appendChild(opt);
      }
    }

    const supportsSink = typeof HTMLMediaElement !== "undefined" &&
      typeof HTMLMediaElement.prototype.setSinkId === "function";
    if (!supportsSink) {
      sendDevice.disabled = true;
      sendDevice.title = "Speaker selection (setSinkId) is not supported by this browser.";
    }
  }

  btnRefreshDevicesListen.addEventListener("click", () => loadAudioDevices(true));
  btnRefreshDevicesSend.addEventListener("click", () => loadAudioDevices(true));
  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener("devicechange", () => loadAudioDevices(false));
  }

  // --- Load profiles & inbox ---
  const profileMeta = new Map();

  function formatSize(n) {
    if (!Number.isFinite(n) || n < 0) return "0 B";
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  async function loadProfiles() {
    const res = await fetch("/api/profiles");
    const data = await res.json();
    maxTransferBytes = data.max_transfer_bytes || 65536;
    profileMeta.clear();
    for (const sel of [listenProfile, sendProfile, chatProfile]) {
      sel.innerHTML = "";
      for (const p of data.profiles) {
        profileMeta.set(p.name, p);
        const opt = document.createElement("option");
        opt.value = p.name;
        const tier = p.phy === "ofdm" ? "OFDM" : (p.modulation === "mfsk" ? "MFSK" : "FSK");
        const speedLabel = p.phy === "ofdm" && p.estimated_kbps
          ? `~${p.estimated_kbps} kbps, max ${formatSize(p.max_transfer_bytes)}`
          : (p.throughput_bps
            ? `~${p.throughput_bps >= 10 ? Math.round(p.throughput_bps) : p.throughput_bps} B/s`
            : `${p.symbol_duration_ms}ms`);
        opt.textContent = `[${tier}] ${p.name} (${p.modulation}, ${speedLabel})`;
        if (p.name === data.default) opt.selected = true;
        sel.appendChild(opt);
      }
    }
    updateByteCounter();
  }

  function renderMessages(messages) {
    if (!messages || messages.length === 0) {
      inboxList.innerHTML = '<p class="muted">No messages received yet.</p>';
      return;
    }
    inboxList.innerHTML = "";
    for (const m of messages) {
      const item = document.createElement("div");
      item.className = "msg-item";

      const meta = document.createElement("div");
      meta.className = "msg-meta";
      const fec = (m.header_errors_corrected || 0) + (m.body_errors_corrected || 0);
      const flags = [];
      if (m.encrypted) flags.push("encrypted");
      if (m.compressed) flags.push("compressed");
      if (m.total_chunks && m.total_chunks > 1) flags.push(`${m.total_chunks} chunks`);
      const ts = m.timestamp_utc ? new Date(m.timestamp_utc).toLocaleString() : "just now";
      meta.textContent = `${ts} · ${m.profile} · SNR ${m.snr_db} dB · FEC ${fec} B${flags.length ? " · " + flags.join(", ") : ""}`;
      item.appendChild(meta);

      if (m.payload_type === "file") {
        const row = document.createElement("div");
        row.className = "msg-file-row";
        const info = document.createElement("span");
        info.textContent = `File: ${m.filename || "received.bin"} (${m.size_bytes || 0} B)`;
        row.appendChild(info);
        if (m.saved_file) {
          const baseName = m.saved_file.split("/").pop();
          const dl = document.createElement("a");
          dl.href = `/api/files/${encodeURIComponent(baseName)}`;
          dl.className = "btn btn-primary btn-sm";
          dl.textContent = "Download File";
          row.appendChild(dl);
        }
        item.appendChild(row);
      } else {
        const body = document.createElement("p");
        body.className = "msg-body";
        body.textContent = m.text;
        item.appendChild(body);
      }

      inboxList.appendChild(item);
    }
  }

  async function refreshInbox() {
    try {
      const res = await fetch("/api/messages");
      const data = await res.json();
      renderMessages(data.messages);
    } catch (err) {
      appendLog(`Failed to load inbox: ${err}`, "err");
    }
  }

  btnRefreshInbox.addEventListener("click", refreshInbox);

  async function refreshTransfers() {
    if (!transfersList) return;
    try {
      const res = await fetch("/api/transfers");
      const data = await res.json();
      const items = data.transfers || [];
      if (items.length === 0) {
        transfersList.innerHTML = '<p class="muted">No incomplete resumable transfers.</p>';
        return;
      }
      transfersList.innerHTML = "";
      for (const t of items) {
        const div = document.createElement("div");
        div.className = "msg-item";
        const meta = document.createElement("div");
        meta.className = "msg-meta";
        meta.textContent = `tid=0x${t.transfer_id} · ${t.profile || "ofdm"} · ${t.received_chunks}/${t.total_chunks} (${t.percent_complete}%)`;
        div.appendChild(meta);

        const row = document.createElement("div");
        row.className = "msg-file-row";
        const info = document.createElement("span");
        info.textContent = `${t.filename || "(awaiting manifest)"} (${formatSize(t.file_size)}) · missing: ${t.missing_spec || "none"}`;
        row.appendChild(info);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-secondary btn-sm";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          await fetch(`/api/transfers/${encodeURIComponent(t.transfer_id)}`, { method: "DELETE" });
          refreshTransfers();
        });
        row.appendChild(delBtn);
        div.appendChild(row);
        transfersList.appendChild(div);
      }
    } catch (_) {}
  }

  if (btnRefreshTransfers) {
    btnRefreshTransfers.addEventListener("click", refreshTransfers);
  }

  // --- Listen via Browser Mic + WebSocket ---
  async function startListening() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      appendLog(
        "Microphone API unavailable. On LAN devices, open via https:// (start server with --https).",
        "err"
      );
      return;
    }

    try {
      const audioConstraints = {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      };
      if (listenDevice.value) {
        audioConstraints.deviceId = { exact: listenDevice.value };
      }
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: audioConstraints,
        video: false,
      });
      // Now that mic permission is granted, refresh labels in both dropdowns
      loadAudioDevices(false);
    } catch (err) {
      appendLog(`Microphone permission denied: ${err.message || err}`, "err");
      return;
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx({ sampleRate: 48000 });
    await audioCtx.resume();

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/listen`);
    ws.binaryType = "arraybuffer";

    ws.onopen = async () => {
      ws.send(
        JSON.stringify({
          type: "start",
          profile: listenProfile.value,
          passphrase: listenPassphrase.value || null,
          sample_rate: audioCtx.sampleRate,
          save: listenSave.checked,
          arq: Boolean(listenArq && listenArq.checked),
          warmup_s: 0.25,
        })
      );

      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      if (audioCtx.audioWorklet) {
        await audioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
        processorNode = new AudioWorkletNode(audioCtx, "pcm-streamer");
        processorNode.port.onmessage = (ev) => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(ev.data);
          }
        };
        sourceNode.connect(processorNode);
      } else {
        // Fallback for older browsers without AudioWorklet
        processorNode = audioCtx.createScriptProcessor(2048, 1, 1);
        processorNode.onaudioprocess = (ev) => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            const copy = new Float32Array(ev.inputBuffer.getChannelData(0));
            ws.send(copy.buffer);
          }
        };
        sourceNode.connect(processorNode);
        processorNode.connect(audioCtx.destination);
      }

      isListening = true;
      btnListen.textContent = "Stop Listening";
      btnListen.classList.remove("btn-primary");
      btnListen.classList.add("btn-danger");
      setPill(listenState, "LISTENING", "pill-live");
      appendLog(`Listening (${listenProfile.value} @ ${audioCtx.sampleRate} Hz)...`, "ok");
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "level") {
        micDbfs.textContent = `${msg.dbfs.toFixed(1)} dBFS`;
        const pct = Math.max(0, Math.min(100, ((msg.dbfs + 60) / 60) * 100));
        micMeterFill.style.width = `${pct}%`;
      } else if (msg.type === "sync") {
        setPill(listenState, "SYNC", "pill-sync");
        appendLog(`Chirp sync detected (SNR ${msg.snr_db} dB, score ${msg.score})`, "warn");
      } else if (msg.type === "header") {
        setPill(listenState, "RECEIVING", "pill-sync");
        const cinfo = msg.total_chunks > 1 ? ` chunk ${msg.chunk_index + 1}/${msg.total_chunks}` : "";
        appendLog(
          `Header OK:${cinfo} ${msg.body_len} B (enc=${msg.encrypted ? "yes" : "no"}, fec=${msg.header_fec})`,
          "warn"
        );
      } else if (msg.type === "manifest") {
        appendLog(
          `Manifest: tid=0x${msg.transfer_id} ${msg.filename || "text"} (${formatSize(msg.file_size)}, ${msg.total_chunks} chunks)`,
          "ok"
        );
        refreshTransfers();
      } else if (msg.type === "chunk") {
        chunkProgressWrap.classList.remove("hidden");
        const pct = Math.round((msg.received / Math.max(1, msg.total)) * 100);
        const speedInfo = msg.kbps > 0 ? ` · ${msg.kbps} KB/s` : "";
        const etaInfo = msg.eta_s != null ? ` · ETA ${formatEta(msg.eta_s)}` : "";
        const resInfo = msg.resumed ? " [resumed]" : "";
        chunkProgressLabel.textContent = `${msg.received} / ${msg.total} chunks (0x${msg.transfer_id})${speedInfo}${etaInfo}${resInfo}`;
        chunkProgressFill.style.width = `${pct}%`;
        appendLog(
          `Chunk ${msg.received}/${msg.total} (idx=${msg.chunk_index}, fec=${msg.body_fec} B${msg.duplicate ? ", dup" : ""}${speedInfo})`,
          "warn"
        );
      } else if (msg.type === "tx_audio") {
        appendLog(`ARQ TX: sending ${msg.reason} (${msg.duration_s}s)...`, "ok");
        playChatWavBase64(msg.wav_b64, msg.delay_ms || 0);
      } else if (msg.type === "message") {
        setPill(listenState, "LISTENING", "pill-live");
        chunkProgressWrap.classList.add("hidden");
        chunkProgressFill.style.width = "0%";
        appendLog(`Decoded ${msg.record.payload_type || "message"}: ${msg.record.text.slice(0, 60)}`, "ok");
        refreshInbox();
        refreshTransfers();
      } else if (msg.type === "error") {
        setPill(listenState, "LISTENING", "pill-live");
        appendLog(`Error: ${msg.message}`, "err");
      }
    };

    ws.onclose = () => {
      if (isListening) stopListening(false);
    };

    ws.onerror = () => {
      appendLog("WebSocket connection error.", "err");
    };
  }

  function stopListening(sendStop = true) {
    isListening = false;
    if (ws) {
      if (sendStop && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "stop" }));
      }
      ws.close();
      ws = null;
    }
    if (processorNode) {
      processorNode.disconnect();
      processorNode = null;
    }
    if (sourceNode) {
      sourceNode.disconnect();
      sourceNode = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    if (audioCtx) {
      audioCtx.close();
      audioCtx = null;
    }
    btnListen.textContent = "Start Listening";
    btnListen.classList.remove("btn-danger");
    btnListen.classList.add("btn-primary");
    setPill(listenState, "IDLE", "pill-idle");
    micMeterFill.style.width = "0%";
    micDbfs.textContent = "-120.0 dBFS";
    appendLog("Listener stopped.");
  }

  btnListen.addEventListener("click", () => {
    if (isListening) {
      stopListening(true);
    } else {
      startListening();
    }
  });

  // --- Decode uploaded WAV ---
  wavUploadInput.addEventListener("change", async () => {
    const file = wavUploadInput.files[0];
    if (!file) return;
    wavUploadStatus.textContent = `Decoding ${file.name}...`;
    const form = new FormData();
    form.append("file", file);
    form.append("profile", listenProfile.value);
    if (listenPassphrase.value) form.append("passphrase", listenPassphrase.value);
    form.append("save", listenSave.checked ? "true" : "false");

    try {
      const res = await fetch("/api/decode-wav", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        wavUploadStatus.textContent = `Decode failed: ${data.detail || res.statusText}`;
        appendLog(`WAV decode error: ${data.detail || res.statusText}`, "err");
      } else {
        wavUploadStatus.textContent = `Decoded (${data.snr_db} dB SNR): "${data.text.slice(0, 60)}"`;
        appendLog(`Decoded WAV (${file.name}): ${data.text}`, "ok");
        refreshInbox();
      }
    } catch (err) {
      wavUploadStatus.textContent = `Upload failed: ${err}`;
    } finally {
      wavUploadInput.value = "";
    }
  });

  // --- Send tab ---
  function formatEta(seconds) {
    if (!Number.isFinite(seconds) || seconds <= 0) return "";
    if (seconds < 60) return `~${Math.max(1, Math.round(seconds))}s`;
    const mins = Math.floor(seconds / 60);
    const secs = Math.round(seconds % 60);
    return `~${mins}m ${secs}s`;
  }

  function updateByteCounter() {
    const bytes = selectedFile
      ? selectedFile.size
      : new TextEncoder().encode(sendText.value).length;
    const meta = profileMeta.get(sendProfile.value);
    const activeMax = (meta && meta.max_transfer_bytes) ? meta.max_transfer_bytes : maxTransferBytes;
    const repeat = parseInt(sendRepeat.value, 10) || 1;
    let etaSuffix = "";
    if (bytes > 0 && meta && meta.throughput_bps > 0) {
      const estSec = ((bytes + 44) / meta.throughput_bps) * repeat;
      etaSuffix = ` · ETA ${formatEta(estSec)}${estSec > 1800 ? " (>30m!)" : ""}`;
    }
    byteCounter.textContent = `${formatSize(bytes)} / ${formatSize(activeMax)}${etaSuffix}`;
    byteCounter.className = bytes > activeMax ? "pill pill-err" : "pill pill-idle";
  }

  sendText.addEventListener("input", updateByteCounter);
  sendProfile.addEventListener("change", updateByteCounter);
  sendRepeat.addEventListener("change", updateByteCounter);

  btnClearFile.addEventListener("click", () => {
    selectedFile = null;
    selectedFileBanner.classList.add("hidden");
    sendText.disabled = false;
    updateByteCounter();
    sendStatus.textContent = "";
  });

  sendFileInput.addEventListener("change", async () => {
    const file = sendFileInput.files[0];
    if (!file) return;
    selectedFile = file;
    selectedFileLabel.textContent = `Attached file: ${file.name} (${file.size} bytes)`;
    selectedFileBanner.classList.remove("hidden");
    sendText.disabled = true;
    updateByteCounter();
    sendStatus.textContent = `Ready to transmit ${file.name}.`;
    sendFileInput.value = "";
  });

  async function requestEncodedWav() {
    const repeat = parseInt(sendRepeat.value, 10) || 1;
    let res;
    if (selectedFile) {
      const form = new FormData();
      form.append("file", selectedFile);
      form.append("profile", sendProfile.value);
      if (sendPassphrase.value) form.append("passphrase", sendPassphrase.value);
      form.append("repeat", String(repeat));
      res = await fetch("/api/encode-file", { method: "POST", body: form });
    } else {
      const text = sendText.value;
      if (!text) {
        sendStatus.textContent = "Enter a message or attach a file first.";
        return null;
      }
      res = await fetch("/api/encode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          profile: sendProfile.value,
          passphrase: sendPassphrase.value || null,
          repeat,
        }),
      });
    }
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      sendStatus.textContent = `Encode error: ${err.detail || res.statusText}`;
      return null;
    }
    const duration = res.headers.get("X-Duration-Seconds") || "?";
    const chunks = res.headers.get("X-Total-Chunks") || "1";
    const buf = await res.arrayBuffer();
    return { buf, duration, chunks };
  }

  btnPlayAudio.addEventListener("click", async () => {
    btnPlayAudio.disabled = true;
    sendStatus.textContent = "Encoding audio...";
    try {
      const encoded = await requestEncodedWav();
      if (!encoded) {
        btnPlayAudio.disabled = false;
        return;
      }
      if (activeAudioEl) {
        activeAudioEl.pause();
        activeAudioEl = null;
      }
      if (activeAudioUrl) {
        URL.revokeObjectURL(activeAudioUrl);
        activeAudioUrl = null;
      }

      const blob = new Blob([encoded.buf], { type: "audio/wav" });
      activeAudioUrl = URL.createObjectURL(blob);
      activeAudioEl = new Audio(activeAudioUrl);

      if (sendDevice.value && typeof activeAudioEl.setSinkId === "function") {
        await activeAudioEl.setSinkId(sendDevice.value);
      }

      activeAudioEl.onended = () => {
        sendStatus.textContent = `Transmission complete (${encoded.duration}s).`;
        btnPlayAudio.disabled = false;
      };
      activeAudioEl.onerror = () => {
        sendStatus.textContent = "Audio playback error.";
        btnPlayAudio.disabled = false;
      };

      const targetLabel = sendDevice.selectedOptions[0]?.textContent || "Default Speaker";
      sendStatus.textContent = `Transmitting (${encoded.duration}s) -> ${targetLabel}...`;
      await activeAudioEl.play();
    } catch (err) {
      sendStatus.textContent = `Playback failed: ${err}`;
      btnPlayAudio.disabled = false;
    }
  });

  btnDownloadWav.addEventListener("click", async () => {
    sendStatus.textContent = "Encoding WAV...";
    const encoded = await requestEncodedWav();
    if (!encoded) return;
    const blob = new Blob([encoded.buf], { type: "audio/wav" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "acoustic_message.wav";
    a.click();
    URL.revokeObjectURL(url);
    sendStatus.textContent = `Downloaded acoustic_message.wav (${encoded.duration}s).`;
  });

  // --- Two-Way Chat tab ---
  let chatActive = false;
  let chatWs = null;
  let chatAudioCtx = null;
  let chatStream = null;
  let chatSource = null;
  let chatProcessor = null;
  let chatTxMuted = false;
  const chatBadges = new Map();
  const chatAckTimers = new Map();

  function addChatBubble(who, senderLabel, text, transferId = null, statusText = "") {
    if (chatFeed.querySelector(".muted")) {
      chatFeed.innerHTML = "";
    }
    const bubble = document.createElement("div");
    bubble.className = `chat-bubble ${who}`;
    const meta = document.createElement("div");
    meta.className = "chat-bubble-meta";
    const statusSpan = document.createElement("span");
    statusSpan.textContent = statusText ? ` · ${statusText}` : "";
    if (transferId) chatBadges.set(transferId, statusSpan);
    meta.textContent = `${senderLabel} · ${new Date().toLocaleTimeString()}`;
    meta.appendChild(statusSpan);

    const body = document.createElement("div");
    body.textContent = text;
    bubble.appendChild(meta);
    bubble.appendChild(body);
    chatFeed.appendChild(bubble);
    chatFeed.scrollTop = chatFeed.scrollHeight;
  }

  async function playChatWavBase64(b64, delayMs = 0) {
    if (delayMs > 0) {
      await new Promise((r) => setTimeout(r, delayMs));
    }
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
    const audio = new Audio(url);
    if (sendDevice.value && typeof audio.setSinkId === "function") {
      try {
        await audio.setSinkId(sendDevice.value);
      } catch (_) {}
    }
    chatTxMuted = true;
    try {
      await new Promise((resolve, reject) => {
        audio.onended = resolve;
        audio.onerror = reject;
        audio.play().catch(reject);
      });
      await new Promise((r) => setTimeout(r, 400)); // reverb cooldown
    } finally {
      chatTxMuted = false;
      URL.revokeObjectURL(url);
    }
  }

  async function startChat() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setPill(chatState, "NO MIC API", "pill-err");
      return;
    }
    const audioConstraints = {
      channelCount: 1,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    };
    if (listenDevice.value) {
      audioConstraints.deviceId = { exact: listenDevice.value };
    }
    chatStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints, video: false });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    chatAudioCtx = new AudioCtx({ sampleRate: 48000 });
    await chatAudioCtx.resume();

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    chatWs = new WebSocket(`${proto}//${location.host}/ws/chat`);
    chatWs.binaryType = "arraybuffer";

    chatWs.onopen = async () => {
      chatWs.send(
        JSON.stringify({
          type: "start",
          profile: chatProfile.value,
          sender: chatName.value.trim() || null,
          passphrase: chatPassphrase.value || null,
          sample_rate: chatAudioCtx.sampleRate,
          save: true,
          warmup_s: 0.25,
        })
      );
      chatSource = chatAudioCtx.createMediaStreamSource(chatStream);
      if (chatAudioCtx.audioWorklet) {
        await chatAudioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
        chatProcessor = new AudioWorkletNode(chatAudioCtx, "pcm-streamer");
        chatProcessor.port.onmessage = (ev) => {
          if (!chatTxMuted && chatWs && chatWs.readyState === WebSocket.OPEN) {
            chatWs.send(ev.data);
          }
        };
        chatSource.connect(chatProcessor);
      }
      chatActive = true;
      btnChatToggle.textContent = "Stop Chat";
      btnChatToggle.classList.replace("btn-primary", "btn-danger");
      setPill(chatState, "ONLINE", "pill-live");
      chatInput.disabled = false;
      btnChatSend.disabled = false;
    };

    chatWs.onmessage = async (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "incoming") {
        addChatBubble("peer", `${msg.sender} (SNR ${msg.snr_db} dB)`, msg.text);
        refreshInbox();
      } else if (msg.type === "ack") {
        const timer = chatAckTimers.get(msg.transfer_id);
        if (timer) clearTimeout(timer);
        chatAckTimers.delete(msg.transfer_id);
        const badge = chatBadges.get(msg.transfer_id);
        if (badge) badge.textContent = " · ✓ Delivered";
      } else if (msg.type === "status" && msg.status === "unconfirmed") {
        const badge = chatBadges.get(msg.transfer_id);
        if (badge) badge.textContent = " · ✗ Unconfirmed";
      } else if (msg.type === "tx_audio") {
        if (msg.reason === "message") {
          addChatBubble("me", chatName.value.trim() || "You", msg.text, msg.transfer_id, "Sending...");
        }
        await playChatWavBase64(msg.wav_b64, msg.delay_ms || 0);
        if (msg.reason === "message" || msg.reason === "timeout_retry") {
          const badge = chatBadges.get(msg.transfer_id);
          if (badge) badge.textContent = " · Waiting ACK...";
          const meta = profileMeta.get(chatProfile.value);
          const timeoutMs = meta && meta.ack_timeout_s ? meta.ack_timeout_s * 1000 : 24000;
          const t = setTimeout(() => {
            if (chatWs && chatWs.readyState === WebSocket.OPEN) {
              chatWs.send(JSON.stringify({ type: "retry", transfer_id: msg.transfer_id }));
            }
          }, timeoutMs);
          chatAckTimers.set(msg.transfer_id, t);
        }
      }
    };

    chatWs.onclose = () => {
      if (chatActive) stopChat();
    };
  }

  function stopChat() {
    chatActive = false;
    for (const t of chatAckTimers.values()) clearTimeout(t);
    chatAckTimers.clear();
    if (chatWs) {
      if (chatWs.readyState === WebSocket.OPEN) {
        chatWs.send(JSON.stringify({ type: "stop" }));
      }
      chatWs.close();
      chatWs = null;
    }
    if (chatProcessor) { chatProcessor.disconnect(); chatProcessor = null; }
    if (chatSource) { chatSource.disconnect(); chatSource = null; }
    if (chatStream) { chatStream.getTracks().forEach((t) => t.stop()); chatStream = null; }
    if (chatAudioCtx) { chatAudioCtx.close(); chatAudioCtx = null; }
    btnChatToggle.textContent = "Start Chat";
    btnChatToggle.classList.replace("btn-danger", "btn-primary");
    setPill(chatState, "OFFLINE", "pill-idle");
    chatInput.disabled = true;
    btnChatSend.disabled = true;
  }

  btnChatToggle.addEventListener("click", () => (chatActive ? stopChat() : startChat()));

  function sendChatMessage() {
    const text = chatInput.value.trim();
    if (!text || !chatWs || chatWs.readyState !== WebSocket.OPEN) return;
    chatWs.send(JSON.stringify({ type: "send", text }));
    chatInput.value = "";
  }

  btnChatSend.addEventListener("click", sendChatMessage);
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendChatMessage();
  });

  // Init
  loadProfiles();
  loadAudioDevices(false);
  refreshInbox();
  refreshTransfers();
})();
