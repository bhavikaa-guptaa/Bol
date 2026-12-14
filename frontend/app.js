// Bol — Hinglish Speech Coach Frontend (wired to live Python backend)

const $ = (id) => document.getElementById(id);

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const state = {
  coachBlob: null,
  coachName: null,
  sampleId: "standup_rushed",
  benchBlob: null,
  benchName: null,
  mediaRecorder: null,
  speechRec: null,
  hasBackendStt: false,
  txSource: "sample",
  report: null,
  timer: null,
};

function getApiKeys() {
  return {
    openai: ($("key-openai").value || "").trim(),
    gemini: ($("key-gemini").value || "").trim(),
    deepgram: ($("key-deepgram").value || "").trim(),
  };
}

// ---------- Web Audio -> 16kHz Mono PCM WAV ----------
function encodeWavPCM16(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function decodeAndEncodeWav(blob) {
  const arrayBuf = await blob.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return blob;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
    const targetSr = 16000;
    const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * targetSr), targetSr);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return encodeWavPCM16(rendered.getChannelData(0), targetSr);
  } finally {
    await ctx.close();
  }
}

// ---------- Navigation ----------
$("nav").onclick = (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  [...$("nav").children].forEach((x) => {
    x.setAttribute("aria-pressed", x === b ? "true" : "false");
    $(x.dataset.v).hidden = x !== b;
  });
  if (b.dataset.v === "keys") refreshEngines();
};

function hasAnyLiveStt() {
  const keys = getApiKeys();
  return state.hasBackendStt || Boolean(keys.openai || keys.gemini || keys.deepgram);
}

// ---------- Audio Upload & Mic Recording ----------
async function loadCoachAudio(blob, filename, { keepTranscript = false } = {}) {
  state.sampleId = null;
  if (!keepTranscript) {
    $("tx").value = "";
    state.txSource = "none";
  }
  [...$("pick").children].forEach((x) => x.setAttribute("aria-pressed", "false"));
  $("msg").textContent = "Preparing 16kHz WAV…";
  try {
    const wav = await decodeAndEncodeWav(blob);
    state.coachBlob = wav;
    state.coachName = (filename || "recording").replace(/\.[^.]+$/, "") + ".wav";
    $("au").src = URL.createObjectURL(wav);
    $("au").hidden = false;
    $("msg").textContent = $("tx").value.trim()
      ? "Audio + live transcript ready. Click Analyze my take."
      : hasAnyLiveStt()
      ? "Audio ready. Click Analyze my take to transcribe."
      : "Audio ready. Type what you said (or add an STT engine in Engines), then click Analyze my take.";
  } catch {
    state.coachBlob = blob;
    state.coachName = filename || "recording.webm";
    $("au").src = URL.createObjectURL(blob);
    $("au").hidden = false;
    $("msg").textContent = "Audio loaded. Click Analyze my take.";
  }
}

$("up").onchange = (e) => {
  const file = e.target.files[0];
  if (file) loadCoachAudio(file, file.name, { keepTranscript: false });
};

$("tx").addEventListener("input", () => {
  state.txSource = "manual";
});

$("rec").onclick = async () => {
  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    if (state.speechRec) {
      try { state.speechRec.stop(); } catch {}
    }
    state.mediaRecorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const parts = [];
    const mr = new MediaRecorder(stream);
    state.mediaRecorder = mr;
    state.sampleId = null;
    $("tx").value = "";
    state.txSource = "none";

    // Start browser SpeechRecognition live preview when available (Chrome/Edge/Safari)
    let liveFinal = "";
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRec) {
      try {
        const sr = new SpeechRec();
        sr.continuous = true;
        sr.interimResults = true;
        sr.lang = "en-IN";
        sr.onresult = (ev) => {
          let interim = "";
          liveFinal = "";
          for (let i = 0; i < ev.results.length; i++) {
            const txt = ev.results[i][0].transcript;
            if (ev.results[i].isFinal) liveFinal += txt + " ";
            else interim += txt;
          }
          const combined = (liveFinal + interim).trim();
          if (combined) {
            $("tx").value = combined;
            state.txSource = "browser_stt";
          }
        };
        sr.onerror = () => {};
        sr.start();
        state.speechRec = sr;
      } catch {
        state.speechRec = null;
      }
    }

    mr.ondataavailable = (e) => e.data && e.data.size > 0 && parts.push(e.data);
    mr.onstop = () => {
      if (state.speechRec) {
        try { state.speechRec.stop(); } catch {}
        state.speechRec = null;
      }
      stream.getTracks().forEach((t) => t.stop());
      $("rec").textContent = "Record mic";
      loadCoachAudio(
        new Blob(parts, { type: mr.mimeType || "audio/webm" }),
        "mic_recording.wav",
        { keepTranscript: state.txSource === "browser_stt" }
      );
    };
    mr.start();
    $("rec").textContent = "Stop recording";
    $("msg").textContent = SpeechRec ? "Recording + transcribing live…" : "Recording…";
  } catch {
    $("msg").textContent = "Mic permission denied or unavailable. Upload an audio file instead.";
  }
};

// ---------- Sample Switcher & Coach Analysis ----------
async function analyzeTake({ sampleId = null } = {}) {
  clearInterval(state.timer);
  $("an").disabled = true;
  $("msg").textContent = "Analyzing…";

  try {
    const form = new FormData();
    const tx = $("tx").value.trim();
    const engine = $("coach-engine").value;
    const effectiveSampleId = sampleId || (!state.coachBlob ? state.sampleId : null);

    if (effectiveSampleId) {
      form.append("sample_id", effectiveSampleId);
      $("au").src = `/api/sample-audio/${encodeURIComponent(effectiveSampleId)}`;
      $("au").hidden = false;
    } else if (state.coachBlob) {
      form.append("audio", state.coachBlob, state.coachName || "audio.wav");
    }

    if (tx && !sampleId) form.append("transcript", tx);
    // If browser live STT generated the text and user has a backend STT ready in Auto mode, let backend STT run on the audio
    const effectiveEngine =
      engine === "auto" && state.txSource === "browser_stt" && !hasAnyLiveStt()
        ? "manual"
        : engine;
    if (effectiveEngine) form.append("engine", effectiveEngine);
    form.append("api_keys", JSON.stringify(getApiKeys()));

    const resp = await fetch("/api/coach/analyze", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Analysis failed");

    if (sampleId || data.transcript) {
      $("tx").value = data.transcript || "";
    }
    state.report = data;
    renderCoachReport(data);
    $("msg").textContent = `Analyzed via ${data.stt_engine} (${data.stt_mode}).`;
  } catch (err) {
    $("msg").textContent = err.message;
  } finally {
    $("an").disabled = false;
  }
}

$("an").onclick = () => analyzeTake({ sampleId: null });

$("pick").onclick = (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  state.sampleId = b.dataset.s;
  state.coachBlob = null;
  [...$("pick").children].forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
  analyzeTake({ sampleId: state.sampleId });
};

function markWord(n) {
  document.querySelectorAll(".w").forEach((el) => el.classList.toggle("on", +el.dataset.n === n));
  document.querySelectorAll(".wave i").forEach((el) => el.classList.toggle("p", +el.dataset.n <= n));
}

function renderCoachReport(data) {
  const words = data.annotated_words || [];
  const contour = (data.acoustic && data.acoustic.energy_contour) || [];
  $("play").textContent = "Play timeline";
  $("wave").hidden = words.length === 0 && contour.length === 0;
  $("play").hidden = words.length === 0;

  if (words.length > 0) {
    $("words").innerHTML = words
      .map((w, n) => {
        const isHi = w.language === "hi" || w.language === "mixed";
        const cls = ["w", isHi ? "hi" : "en", w.is_filler ? "f" : "", w.unclear ? "u" : ""]
          .filter(Boolean)
          .join(" ");
        return `<button class="${cls}" data-n="${n}">${esc(w.word)}</button>`;
      })
      .join(" ");
  } else if (contour.length > 0) {
    $("words").innerHTML = `<span class="key">Acoustic recording loaded (${data.acoustic.duration_sec}s). Type what you said above or configure an STT engine for word-level highlights.</span>`;
  } else {
    $("words").innerHTML = `<span class="key">No words to display.</span>`;
  }

  // Build vertical waveform bars from words or acoustic energy contour
  const medianDb = data.acoustic && data.acoustic.speech_median_db != null ? data.acoustic.speech_median_db : -22;
  if (words.length > 0) {
    $("wave").innerHTML = words
      .flatMap((w, n) => {
        const isHi = w.language === "hi" || w.language === "mixed";
        const energyBoost =
          w.energy_db != null ? Math.max(12, Math.min(92, 68 + (w.energy_db - medianDb) * 2.5)) : w.unclear ? 24 : 58;
        return [0, 1, 2].map((k) => {
          const h = Math.max(12, Math.min(96, energyBoost + Math.sin(n * 3 + k * 2) * (w.unclear ? 10 : 22)));
          return `<i class="${isHi ? "h" : ""}" data-n="${n}" style="height:${h.toFixed(1)}%"></i>`;
        });
      })
      .join("");
  } else {
    $("wave").innerHTML = contour
      .slice(0, 80)
      .map((pt, i) => {
        const h = Math.max(10, Math.min(95, ((pt.db + 60) / 50) * 90));
        return `<i data-n="${i}" style="height:${h.toFixed(1)}%"></i>`;
      })
      .join("");
  }

  const p = data.pacing || {};
  const f = data.fillers || {};
  const unclearCount = (data.unclear_words || []).length;
  const cmi = p.cmi ? `${p.cmi.cmi}%` : "0%";
  const paceLabel = (p.pace_band || "").replace(/_/g, " ");
  const scoreVal = data.scores && data.scores.overall != null ? `${data.scores.overall}/100` : "–";
  const wpmVal = p.pacing_measured ? (words.length ? `${p.articulation_wpm}` : `~${p.syllables_per_sec} syl/s`) : "–";
  const wpmSub = p.pacing_measured
    ? (words.length ? `words per minute, ${paceLabel}` : `${p.pause_count} pauses, ${p.hesitations_count} hesitations`)
    : "add audio to measure pace";

  $("stats").innerHTML = [
    [scoreVal, words.length ? "overall score" : "acoustic-only mode"],
    [wpmVal, wpmSub],
    [words.length ? `${f.total_fillers}` : "–", words.length ? `fillers, ${f.filler_percentage}% of words` : "needs transcript/STT for fillers"],
    [words.length ? `${unclearCount}` : "–", words.length ? `unclear words, code-mixing ${cmi}` : `${p.duration_sec || 0}s total audio`],
  ]
    .map((a) => `<div><b>${esc(a[0])}</b><span>${esc(a[1])}</span></div>`)
    .join("");

  const tips = data.coaching_tips || [];
  $("plan").innerHTML =
    '<h2 style="margin:0 0 8px">Try this next take</h2>' +
    tips.map((t) => `<p><b>${esc(t.area)}:</b> ${esc(t.message)}</p>`).join("");

  $("note").textContent = "Tap a word to see how it sounded.";
  $("words").onclick = (e) => {
    const b = e.target.closest(".w");
    if (!b) return;
    const idx = +b.dataset.n;
    const w = words[idx];
    if (!w) return;
    markWord(idx);
    const audio = $("au");
    if (audio.src && !Number.isNaN(w.start)) {
      audio.currentTime = Math.max(0, w.start - 0.04);
    }
    const langName = w.language === "hi" ? "Hindi" : w.language === "mixed" ? "Mixed" : "English";
    const meta = [
      `<b>${esc(w.word)}</b> · ${langName}`,
      w.is_filler ? "filler" : null,
      w.is_switch_point ? "switch point ⇄" : null,
      w.energy_db != null ? `${w.energy_db} dB` : null,
      w.confidence != null ? `conf ${w.confidence}` : null,
    ]
      .filter(Boolean)
      .join(" · ");
    const detail = w.unclear
      ? `${w.unclear.reasons.map(esc).join(" ")} ${esc(w.unclear.suggestion)}`
      : "No clarity issue flagged.";
    $("note").innerHTML = `${meta}<br>${detail}`;
  };
}

// Timeline playback synced with <audio> timestamps when available
$("play").onclick = () => {
  clearInterval(state.timer);
  const words = (state.report && state.report.annotated_words) || [];
  if (!words.length) return;
  const audio = $("au");

  if (audio.src) {
    if (!audio.paused) {
      audio.pause();
      $("play").textContent = "Play timeline";
      return;
    }
    audio.currentTime = 0;
    audio.play().catch(() => {});
    $("play").textContent = "Pause timeline";
    state.timer = setInterval(() => {
      const t = audio.currentTime;
      let active = 0;
      for (let i = 0; i < words.length; i++) {
        if (t >= words[i].start) active = i;
      }
      markWord(active);
      if (audio.ended || audio.paused) {
        clearInterval(state.timer);
        $("play").textContent = "Play timeline";
      }
    }, 60);
    return;
  }

  let n = 0;
  markWord(0);
  state.timer = setInterval(() => {
    if (++n >= words.length) {
      clearInterval(state.timer);
      return;
    }
    markWord(n);
  }, 360);
};

// ---------- STT Failures Tab ----------
$("eng").innerHTML = [
  ["faster_whisper", "Faster-Whisper", false],
  ["openai_whisper", "OpenAI Whisper", false],
  ["gemini_stt", "Gemini STT", false],
  ["deepgram", "Deepgram Nova-2", false],
  ["simulated_profile", "Simulated profiles", true],
]
  .map(([id, label, checked]) => `<label><input type="checkbox" value="${id}" ${checked ? "checked" : ""}>${label}</label>`)
  .join("");

$("bench-up").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    state.benchBlob = await decodeAndEncodeWav(file);
    state.benchName = file.name.replace(/\.[^.]+$/, "") + ".wav";
  } catch {
    state.benchBlob = file;
    state.benchName = file.name;
  }
  $("bench-msg").textContent = `Loaded ground-truth audio: ${file.name}`;
};

async function runBenchmark(liveAudio) {
  $("bench-msg").textContent = "Running benchmark…";
  try {
    const checked = [...$("eng").querySelectorAll("input:checked")].map((el) => el.value);
    if (!checked.length) throw new Error("Select at least one engine.");

    const engines = [];
    checked.forEach((eng) => {
      if (eng === "simulated_profile") {
        engines.push(
          { engine: "simulated_profile", model: "whisper-en-prior" },
          { engine: "simulated_profile", model: "whisper-multi-script-drift" },
          { engine: "simulated_profile", model: "cloud-en-in-asr" },
          { engine: "simulated_profile", model: "hinglish-aware-prompted" }
        );
      } else {
        engines.push({ engine: eng, model: "" });
      }
    });

    const form = new FormData();
    form.append("engines", JSON.stringify(engines));
    form.append("api_keys", JSON.stringify(getApiKeys()));
    if (liveAudio) {
      const ref = $("bench-ref").value.trim();
      if (!state.benchBlob || !ref) {
        throw new Error("Upload ground-truth audio and type the reference transcript first.");
      }
      form.append("audio", state.benchBlob, state.benchName || "bench.wav");
      form.append("reference", ref);
    }

    const resp = await fetch("/api/benchmark/run", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Benchmark failed");
    renderBenchmark(data);
    $("bench-msg").textContent =
      data.errors && data.errors.length
        ? data.errors.map((er) => `${er.engine}: ${er.error}`).join(" | ")
        : `Evaluated ${data.summary.total_evaluations} utterance runs.`;
  } catch (err) {
    $("bench-msg").textContent = err.message;
  }
}

$("btn-corpus-bench").onclick = () => runBenchmark(false);
$("btn-live-bench").onclick = () => runBenchmark(true);

function renderBenchmark(data) {
  const summaries = (data.summary && data.summary.engine_summaries) || [];
  const pct = (v) => `${(v * 100).toFixed(1)}%`;

  // Horizontal switch-point WER bars
  const maxSw = Math.max(30, ...summaries.map((s) => s.avg_switch_point_wer * 100));
  $("bars").innerHTML = summaries
    .map((s) => {
      const sw = +(s.avg_switch_point_wer * 100).toFixed(1);
      const widthPct = Math.max(1, (sw / maxSw) * 100);
      return `<div class="bar"><small>${esc(s.model)} (${esc(s.mode)}), keeps ${pct(s.avg_filler_retention)} of fillers</small><div style="width:${widthPct}%"></div><b>${sw}%</b></div>`;
    })
    .join("");

  // Table
  const header = "<tr><th>Profile / Model</th><th>Mode</th><th>Strict WER</th><th>Norm WER</th><th>Switch WER</th><th>Mono WER</th><th>Hindi WER</th><th>English WER</th><th>Fillers kept</th><th>Top failures</th></tr>";
  const rows = summaries
    .map((s) => {
      const top =
        Object.entries(s.failure_totals || {})
          .sort((a, b) => b[1] - a[1])
          .slice(0, 3)
          .map(([k, v]) => `${k.replace(/_/g, " ")} (${v})`)
          .join(", ") || "None";
      return `<tr><td>${esc(s.model)}</td><td>${esc(s.mode)}</td><td>${pct(s.avg_wer)}</td><td>${pct(s.avg_normalized_wer)}</td><td>${pct(s.avg_switch_point_wer)}</td><td>${pct(s.avg_monolingual_wer)}</td><td>${pct(s.avg_hi_wer)}</td><td>${pct(s.avg_en_wer)}</td><td>${pct(s.avg_filler_retention)}</td><td>${esc(top)}</td></tr>`;
    })
    .join("");
  $("tbl").innerHTML = header + rows;

  // Word-level alignment chips
  $("align").innerHTML = (data.evaluations || [])
    .slice(0, 12)
    .map((ev) => {
      const chips = (ev.alignments || [])
        .map((a) => {
          if (a.op === "equal") return `<span>${esc(a.ref_word)}</span>`;
          if (a.op === "sub") return `<span class="x" title="${esc(a.notes)}">${esc(a.ref_word)} → ${esc(a.hyp_word)}</span>`;
          if (a.op === "del") return `<span class="x" title="${esc(a.notes)}">${esc(a.ref_word)} → (dropped)</span>`;
          return `<span class="x" title="${esc(a.notes)}">+${esc(a.hyp_word)}</span>`;
        })
        .join("");
      return `<b>${esc(ev.utterance_id)}, ${esc(ev.model)}</b><br><span class="key">WER ${pct(ev.wer)}, switch WER ${pct(ev.switch_point_wer)}, fillers kept ${pct(ev.filler_retention_rate)}</span><div class="chips">${chips}</div>`;
    })
    .join("");
}

// Compare two transcripts via backend API
$("diff").onclick = async () => {
  const ref = $("ref").value.trim();
  const hyp = $("hyp").value.trim();
  if (!ref) {
    $("out").textContent = "Add a reference first.";
    return;
  }
  const resp = await fetch("/api/benchmark/compare-text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reference: ref, hypothesis: hyp }),
  });
  const ev = await resp.json();
  const tokens = (ev.alignments || [])
    .map((a) => {
      if (a.op === "equal") return esc(a.ref_word);
      if (a.op === "sub") return `<s>${esc(a.ref_word)}</s> <span class="en">${esc(a.hyp_word)}</span>`;
      if (a.op === "del") return `<s>${esc(a.ref_word)}</s>`;
      return `<span class="en">+${esc(a.hyp_word)}</span>`;
    })
    .join(" ");
  $("out").innerHTML = `<p>${tokens}</p><p class="key">WER: ${(ev.wer * 100).toFixed(1)}% · Switch-Point WER: ${(ev.switch_point_wer * 100).toFixed(1)}% · Filler retention: ${(ev.filler_retention_rate * 100).toFixed(0)}%</p>`;
};

// ---------- Engines Tab ----------
async function refreshEngines() {
  $("engines-msg").textContent = "Checking…";
  try {
    const resp = await fetch("/api/engines/status", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_keys: getApiKeys() }),
    });
    const data = await resp.json();
    state.hasBackendStt = (data.engines || []).some(
      (e) => e.kind !== "simulated" && e.ready
    );
    $("cards").innerHTML = (data.engines || [])
      .map(
        (eng) =>
          `<div><h3>${esc(eng.name)}</h3><span>${esc(eng.kind)}, ${esc(eng.default_model)}</span><p>${eng.ready ? "Ready" : "Setup needed"}: ${esc(eng.status)}</p></div>`
      )
      .join("");
    $("engines-msg").textContent = "Updated.";
  } catch (err) {
    $("engines-msg").textContent = err.message;
  }
}

$("btn-refresh-engines").onclick = refreshEngines;

// Initial load: run default Standup sample, corpus benchmark, and engine status from live backend
analyzeTake({ sampleId: "standup_rushed" });
runBenchmark(false);
refreshEngines();
