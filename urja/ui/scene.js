// URJA Futuristic Tech Aurora Core — pure 2D Canvas (zero WebGL / zero Three.js),
// state-adaptive FPS cap, and zero rendering when hidden.
(function () {
  'use strict';

  // ---------------------------------------------------------------- config
  const FPS = 30;
  const STATE_FPS = {
    idle: 30,
    listening: 20,
    thinking: 6,     // keep CPU free during Whisper STT + Ollama inference
    writing: 6,      // low-FPS state while generating files
    shutdown: 6,     // low-FPS warning state during PC shutdown countdown
    speaking: 20,
    action: 30,
  };
  const ACTION_HOLD_MS = 1400;

  // Per-state animation parameters; eased smoothly each frame
  const STATE_PARAMS = {
    idle:      { speed: 1.0, swirl: 1.0, glow: 0.65, expand: 0.00, scan: 0.25, lock: 0 },
    listening: { speed: 1.5, swirl: 1.4, glow: 0.85, expand: 0.08, scan: 0.45, lock: 0 },
    thinking:  { speed: 3.4, swirl: 2.8, glow: 0.95, expand: 0.03, scan: 1.00, lock: 0 },
    writing:   { speed: 1.4, swirl: 1.6, glow: 0.86, expand: 0.02, scan: 0.72, lock: 0 },
    shutdown:  { speed: 2.0, swirl: 2.2, glow: 1.00, expand: 0.04, scan: 0.95, lock: 1 },
    speaking:  { speed: 1.8, swirl: 1.7, glow: 0.90, expand: 0.06, scan: 0.40, lock: 0 },
    action:    { speed: 2.2, swirl: 1.2, glow: 1.00, expand: -0.06, scan: 0.85, lock: 1 },
  };

  // Online aurora palette (neon emerald, electric cyan, neon blue, deep aqua-indigo)
  // Offline palette shifts smoothly to amber/gold.
  const PAL_ONLINE = [
    [0, 255, 157],    // neon aurora green
    [0, 234, 255],    // neon electric cyan
    [36, 130, 255],   // vibrant neon blue
    [0, 255, 210],    // luminous aqua-mint
    [94, 114, 255],   // subtle indigo-blue depth
  ];
  const PAL_OFFLINE = [
    [255, 198, 72],   // bright gold
    [255, 160, 40],   // neon amber
    [255, 112, 36],   // warm orange
    [255, 220, 120],  // soft gold highlight
    [214, 108, 30],   // deep copper
  ];

  // ---------------------------------------------------------------- canvas
  const canvas = document.getElementById('stage');
  const ctx = canvas.getContext('2d', { alpha: true });
  let W = 960, H = 640, CX = 480, CY = 280, BASE_R = 128;

  // Pre-rendered soft circular glow sprite (avoids expensive ctx.filter blur on iGPU/CPU)
  function makeGlowSprite(r, g, b) {
    const s = document.createElement('canvas');
    s.width = s.height = 128;
    const c = s.getContext('2d');
    const grd = c.createRadialGradient(64, 64, 0, 64, 64, 64);
    grd.addColorStop(0.0, `rgba(${r},${g},${b},0.92)`);
    grd.addColorStop(0.28, `rgba(${r},${g},${b},0.42)`);
    grd.addColorStop(0.62, `rgba(${r},${g},${b},0.10)`);
    grd.addColorStop(1.0, `rgba(${r},${g},${b},0.0)`);
    c.fillStyle = grd;
    c.fillRect(0, 0, 128, 128);
    return s;
  }

  const SPRITES_ONLINE = PAL_ONLINE.map((c) => makeGlowSprite(c[0], c[1], c[2]));
  const SPRITES_OFFLINE = PAL_OFFLINE.map((c) => makeGlowSprite(c[0], c[1], c[2]));

  // Lightweight aurora curtains & orbiting energy nodes
  const AURORA_BLOBS = [
    { ci: 0, orbit: 0.42, rx: 1.05, ry: 0.72, spd: 0.55, ph: 0.0,  size: 1.55 },
    { ci: 1, orbit: 0.46, rx: 0.88, ry: 1.08, spd: -0.44, ph: 1.7, size: 1.60 },
    { ci: 2, orbit: 0.48, rx: 1.02, ry: 0.90, spd: 0.37, ph: 3.3,  size: 1.65 },
    { ci: 3, orbit: 0.34, rx: 0.78, ry: 0.85, spd: -0.68, ph: 4.9, size: 1.35 },
    { ci: 4, orbit: 0.52, rx: 0.95, ry: 0.80, spd: 0.29, ph: 2.5,  size: 1.45 },
  ];

  const RIBBONS = [
    { ci: 0, rad: 1.00, amp: 0.055, f1: 2, f2: 3, f3: 5, spd1: 0.90, spd2: -1.30, ph: 0.0,  lw: 2.4, alpha: 0.82 },
    { ci: 1, rad: 0.97, amp: 0.062, f1: 3, f2: 4, f3: 2, spd1: -1.10, spd2: 0.85, ph: 1.9, lw: 2.1, alpha: 0.78 },
    { ci: 2, rad: 1.03, amp: 0.048, f1: 2, f2: 5, f3: 3, spd1: 0.72, spd2: 1.15, ph: 3.7,  lw: 2.0, alpha: 0.72 },
    { ci: 3, rad: 0.92, amp: 0.042, f1: 4, f2: 2, f3: 6, spd1: -0.82, spd2: -0.95, ph: 5.1, lw: 1.5, alpha: 0.55 },
  ];

  const NODES = Array.from({ length: 14 }, (_, i) => ({
    a: (i / 14) * Math.PI * 2,
    rMul: 1.18 + (i % 3) * 0.11,
    spd: (i % 2 === 0 ? 1 : -1) * (0.16 + (i % 4) * 0.07),
    ci: i % 4,
    size: 1.4 + (i % 3) * 0.7,
    ph: i * 1.13,
  }));

  // ---------------------------------------------------------------- state
  const S = {
    state: 'idle',
    prevState: 'idle',
    offline: false,
    brain: 'LOCAL',
    visiblePy: true,
    levelExt: 0,
    levelExtAt: -1e9,
    level: 0,
    off: 0,
    phase: 0,
    actionTimer: null,
    p: { ...STATE_PARAMS.idle },
  };

  const $ = (id) => document.getElementById(id);
  const hudState = $('hud-state'), hudBrain = $('hud-brain'), hudNet = $('hud-net');
  const hudWake = $('hud-wake'), hudLevel = $('hud-level'), transcriptEl = $('transcript');

  function setState(name) {
    if (!STATE_PARAMS[name]) return;
    clearTimeout(S.actionTimer);
    if (name === 'action') {
      if (S.state !== 'action') S.prevState = S.state;
      S.actionTimer = setTimeout(() => setState(S.prevState === 'action' ? 'idle' : S.prevState), ACTION_HOLD_MS);
    }
    S.state = name;
    hudState.textContent = name.toUpperCase();
    $('btn-mic')?.classList.toggle('live', name === 'listening');
    if (running && timerId) { cancelScheduled(); scheduleNext(0); }
  }
  function setOffline(v) {
    S.offline = !!v;
    document.body.classList.toggle('offline', S.offline);
    hudNet.textContent = S.offline ? 'OFFLINE' : 'ONLINE';
  }
  function setBrain(b) {
    S.brain = b === 'CLOUD' ? 'CLOUD' : 'LOCAL';
    hudBrain.textContent = S.brain;
  }
  function setLevel(v) {
    S.levelExt = Math.max(0, Math.min(1, +v || 0));
    S.levelExtAt = performance.now();
  }
  function setTranscript(who, text) {
    const line = makeLine(who);
    line.lastChild.textContent = String(text); // textContent: never interpret as HTML
    pushLine(line);
  }
  function makeLine(who) {
    const line = document.createElement('div');
    line.className = 'line ' + (who === 'user' ? 'user' : 'urja');
    const w = document.createElement('span');
    w.className = 'who';
    w.textContent = who === 'user' ? 'YOU' : 'URJA';
    const t = document.createElement('span');
    line.append(w, t);
    return line;
  }
  function pushLine(line) {
    transcriptEl.appendChild(line);
    while (transcriptEl.children.length > 6) transcriptEl.firstChild.remove();
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
  }
  let activeReply = null;
  function replyBegin() {
    if (activeReply) activeReply.classList.remove('caret');
    const line = makeLine('urja');
    activeReply = line.lastChild;
    activeReply.classList.add('caret');
    pushLine(line);
  }
  function replyAppend(text) {
    if (!activeReply) replyBegin();
    activeReply.textContent += String(text);
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
  }
  function replyEnd() {
    if (activeReply) { activeReply.classList.remove('caret'); activeReply = null; }
  }
  function replyDiscard() {
    if (activeReply) { activeReply.parentElement.remove(); activeReply = null; }
  }
  let noticeTimer = null;
  function setNotice(text) {
    const n = $('notice');
    n.textContent = String(text);
    n.classList.add('show');
    clearTimeout(noticeTimer);
    noticeTimer = setTimeout(() => n.classList.remove('show'), 4000);
  }
  function setSpeechReady(ready) {
    $('btn-mic')?.classList.toggle('ready', !!ready);
  }
  function setWakeStatus(status) {
    if (!hudWake) return;
    const s = String(status || 'off').toUpperCase();
    hudWake.textContent = s;
    hudWake.dataset.status = s.toLowerCase();
  }
  function setWritingProgress(elapsedSec, chars) {
    if (S.state !== 'writing') return;
    const sec = Math.max(0, Math.floor(+elapsedSec || 0));
    const ch = Math.max(0, Math.floor(+chars || 0));
    hudState.textContent = `WRITING · ${sec}s · ${ch} chars`;
  }
  function setResearchProgress(stage, detail) {
    if (S.state !== 'writing') setState('writing');
    const st = String(stage || 'research').toUpperCase();
    const dt = String(detail || '').trim();
    hudState.textContent = dt ? `RESEARCH · ${dt}` : `RESEARCH · ${st}`;
  }
  let shutdownSec = 0;
  function setShutdownCountdown(seconds) {
    shutdownSec = Math.max(0, Math.ceil(+seconds || 0));
    if (shutdownSec > 0) {
      if (S.state !== 'shutdown') setState('shutdown');
      hudState.textContent = `SHUTTING DOWN IN ${shutdownSec}`;
    } else if (S.state === 'shutdown') {
      setState('idle');
    }
  }
  function setVisible(v) {
    S.visiblePy = !!v;
    updateRunning();
  }

  // ---------------------------------------------------------------- level source
  function rawLevel(t, now) {
    if (now - S.levelExtAt < 320) return S.levelExt;
    if (S.state === 'listening') {
      const burst = Math.max(0, Math.sin(t * 1.7) * Math.sin(t * 0.63 + 1.0));
      return 0.08 + 0.55 * burst * (0.65 + 0.35 * Math.sin(t * 7.3));
    }
    if (S.state === 'speaking') {
      const syll = Math.abs(Math.sin(t * 9.0));
      const phrase = 0.55 + 0.45 * Math.sin(t * 2.3);
      return syll * phrase * (phrase > 0.25 ? 1 : 0.2);
    }
    return 0;
  }

  function mixColor(idx, alpha) {
    const a = PAL_ONLINE[idx], b = PAL_OFFLINE[idx];
    const m = S.off;
    const r = Math.round(a[0] + (b[0] - a[0]) * m);
    const g = Math.round(a[1] + (b[1] - a[1]) * m);
    const bl = Math.round(a[2] + (b[2] - a[2]) * m);
    return `rgba(${r},${g},${bl},${alpha.toFixed(3)})`;
  }

  // ---------------------------------------------------------------- render
  function updateAndRender(dt, t, now) {
    const tgt = STATE_PARAMS[S.state];
    const k = 1 - Math.exp(-dt * 4.5);
    for (const key in S.p) S.p[key] += (tgt[key] - S.p[key]) * k;
    const p = S.p;

    const raw = rawLevel(t, now);
    S.level += (raw - S.level) * (raw > S.level ? 1 - Math.exp(-dt * 24) : 1 - Math.exp(-dt * 8));
    const lvl = S.level;
    hudLevel.style.width = (lvl * 100).toFixed(0) + '%';

    S.off += ((S.offline ? 1 : 0) - S.off) * (1 - Math.exp(-dt * 3.5));
    S.phase += dt * p.speed;
    const ph = S.phase;

    const listening = S.state === 'listening';
    const speaking = S.state === 'speaking';
    const thinking = S.state === 'thinking';
    const reactive = (listening || speaking) ? lvl : 0;

    // Core radius responds subtly to state & live audio
    const breathe = Math.sin(t * 1.6) * 0.018;
    const R = BASE_R * (1 + breathe + p.expand + reactive * (speaking ? 0.14 : 0.10));

    ctx.clearRect(0, 0, W, H);
    ctx.save();

    // 1) Soft ambient aurora halo behind orb
    const sprites = S.off > 0.5 ? SPRITES_OFFLINE : SPRITES_ONLINE;
    ctx.globalCompositeOperation = 'lighter';
    const haloSize = R * (3.1 + reactive * 0.55);
    ctx.globalAlpha = 0.22 + p.glow * 0.18 + reactive * 0.16;
    ctx.drawImage(sprites[1], CX - haloSize * 0.5, CY - haloSize * 0.5, haloSize, haloSize);
    const halo2 = R * 2.55;
    ctx.globalAlpha = 0.16 + p.glow * 0.14;
    ctx.drawImage(
      sprites[0],
      CX + Math.cos(ph * 0.55) * R * 0.24 - halo2 * 0.5,
      CY + Math.sin(ph * 0.45) * R * 0.20 - halo2 * 0.5,
      halo2,
      halo2
    );
    ctx.drawImage(
      sprites[2],
      CX - Math.cos(ph * 0.48) * R * 0.26 - halo2 * 0.5,
      CY - Math.sin(ph * 0.52) * R * 0.22 - halo2 * 0.5,
      halo2,
      halo2
    );

    // 2) Outer futuristic HUD rings & calibrated tick dial
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    const outerR = R * (1.28 - p.lock * 0.14);
    const midHudR = R * (1.14 - p.lock * 0.08);

    // Subtle outer circular hairline
    ctx.beginPath();
    ctx.arc(CX, CY, outerR, 0, Math.PI * 2);
    ctx.strokeStyle = mixColor(1, 0.16 + p.scan * 0.12);
    ctx.lineWidth = 1;
    ctx.stroke();

    // 64 calibrated telemetry ticks (expand radially with voice/mic level)
    const nTicks = 64;
    const tickBaseRot = ph * 0.12;
    for (let i = 0; i < nTicks; i++) {
      const a = tickBaseRot + (i / nTicks) * Math.PI * 2;
      const major = (i % 8 === 0);
      const wave = reactive > 0.02 ? (0.5 + 0.5 * Math.sin(a * 6 - t * 9)) * reactive * R * 0.18 : 0;
      const len = (major ? 10 : 4) + wave;
      const r0 = outerR + 3;
      const r1 = r0 + len;
      ctx.beginPath();
      ctx.moveTo(CX + Math.cos(a) * r0, CY + Math.sin(a) * r0);
      ctx.lineTo(CX + Math.cos(a) * r1, CY + Math.sin(a) * r1);
      ctx.strokeStyle = mixColor(major ? 0 : 1, (major ? 0.55 : 0.22) + reactive * 0.35);
      ctx.lineWidth = major ? 1.6 : 1;
      ctx.stroke();
    }

    // Counter-rotating segmented scanner arcs (neon green + electric cyan + blue)
    ctx.globalCompositeOperation = 'lighter';
    const arcSpecs = [
      { r: midHudR,       start: ph * 0.55,          span: 0.95, ci: 0, lw: 2.2, al: 0.50 + p.scan * 0.35 },
      { r: midHudR,       start: ph * 0.55 + Math.PI, span: 0.72, ci: 1, lw: 1.8, al: 0.42 + p.scan * 0.30 },
      { r: outerR + 16,   start: -ph * 0.38,         span: 1.25, ci: 2, lw: 1.8, al: 0.32 + p.scan * 0.32 },
      { r: outerR + 16,   start: -ph * 0.38 + 3.4,   span: 0.85, ci: 0, lw: 1.6, al: 0.36 + p.scan * 0.34 },
    ];
    for (const arc of arcSpecs) {
      ctx.beginPath();
      ctx.arc(CX, CY, arc.r, arc.start, arc.start + arc.span);
      ctx.strokeStyle = mixColor(arc.ci, arc.al);
      ctx.lineWidth = arc.lw;
      ctx.lineCap = 'round';
      ctx.stroke();
    }

    // Action lock-on brackets (4 precision corner arcs snapping inward)
    if (p.lock > 0.03) {
      const lr = R * (1.36 - p.lock * 0.28);
      ctx.lineWidth = 2.4;
      ctx.strokeStyle = mixColor(0, p.lock * 0.92);
      for (let q = 0; q < 4; q++) {
        const qa = q * (Math.PI * 0.5) + Math.PI * 0.25 + ph * 0.2;
        ctx.beginPath();
        ctx.arc(CX, CY, lr, qa - 0.22, qa + 0.22);
        ctx.stroke();
      }
    }

    // 3) Clipped interior of the central orb: deep dark glass + moving neon aurora curtains
    ctx.save();
    ctx.beginPath();
    ctx.arc(CX, CY, R, 0, Math.PI * 2);
    ctx.clip();

    // Deep dark core interior
    ctx.globalCompositeOperation = 'source-over';
    const coreBg = ctx.createRadialGradient(CX, CY - R * 0.15, R * 0.05, CX, CY, R);
    coreBg.addColorStop(0.0, 'rgba(5, 22, 36, 0.88)');
    coreBg.addColorStop(0.68, 'rgba(3, 12, 24, 0.92)');
    coreBg.addColorStop(1.0, 'rgba(2, 7, 15, 0.96)');
    ctx.fillStyle = coreBg;
    ctx.fillRect(CX - R, CY - R, R * 2, R * 2);

    // Moving aurora light curtains orbiting inside the circle (additive neon green/cyan/blue)
    ctx.globalCompositeOperation = 'lighter';
    for (const b of AURORA_BLOBS) {
      const ang = ph * b.spd * p.swirl + b.ph;
      const ox = Math.cos(ang) * R * b.orbit * b.rx;
      const oy = Math.sin(ang * 1.15) * R * b.orbit * b.ry;
      const sz = R * b.size * (1 + reactive * 0.25);
      ctx.globalAlpha = 0.34 + p.glow * 0.22 + reactive * 0.20;
      ctx.drawImage(sprites[b.ci], CX + ox - sz * 0.5, CY + oy - sz * 0.5, sz, sz);
    }

    // Horizontal flowing aurora waves across the inner core (classic northern-lights sheen)
    const nCurtains = 3;
    for (let c = 0; c < nCurtains; c++) {
      ctx.beginPath();
      const yOff = (c - 1) * R * 0.28;
      const step = 12;
      for (let x = -R - step; x <= R + step; x += step) {
        const nx = x / R;
        const wv =
          Math.sin(nx * 2.8 + ph * (1.1 + c * 0.35) + c * 2.1) * R * (0.14 + reactive * 0.16) +
          Math.cos(nx * 4.6 - ph * (0.85 + c * 0.25)) * R * (0.06 + reactive * 0.08);
        const px = CX + x;
        const py = CY + yOff + wv;
        if (x === -R - step) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = mixColor(c, 0.34 + p.glow * 0.24 + reactive * 0.22);
      ctx.lineWidth = R * (0.16 + c * 0.04);
      ctx.lineCap = 'round';
      ctx.stroke();

      // Crisp bright ridge line along each aurora curtain
      ctx.strokeStyle = mixColor((c + 1) % 4, 0.45 + reactive * 0.35);
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    // Subtle dark center vignette + bright inner energy nucleus so the orb has depth
    const centerPulse = R * (0.28 + reactive * 0.28 + (thinking ? Math.sin(t * 6) * 0.06 : 0));
    ctx.globalAlpha = 0.42 + reactive * 0.42;
    ctx.drawImage(sprites[3], CX - centerPulse, CY - centerPulse, centerPulse * 2, centerPulse * 2);

    ctx.restore(); // end interior clip

    // 4) Flowing neon aurora ribbons hugging the circular perimeter
    ctx.globalCompositeOperation = 'lighter';
    const segs = 72;
    const waveBoost = 1 + reactive * (speaking ? 2.4 : 1.9) + (thinking ? 0.7 : 0);
    for (const rb of RIBBONS) {
      ctx.beginPath();
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        const wobble =
          Math.sin(a * rb.f1 + ph * rb.spd1 + rb.ph) * 0.55 +
          Math.cos(a * rb.f2 + ph * rb.spd2 - rb.ph) * 0.30 +
          Math.sin(a * rb.f3 - ph * 1.4) * 0.15;
        const rr = R * rb.rad * (1 + wobble * rb.amp * waveBoost);
        const px = CX + Math.cos(a) * rr;
        const py = CY + Math.sin(a) * rr;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.strokeStyle = mixColor(rb.ci, rb.alpha * (0.72 + p.glow * 0.28));
      ctx.lineWidth = rb.lw + reactive * 1.4;
      ctx.stroke();
    }

    // 5) Crisp central glass/neon perimeter ring & minimalist tech reticle
    ctx.beginPath();
    ctx.arc(CX, CY, R, 0, Math.PI * 2);
    ctx.strokeStyle = mixColor(1, 0.78);
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(CX, CY, R * 0.96, 0, Math.PI * 2);
    ctx.strokeStyle = mixColor(0, 0.35 + reactive * 0.35);
    ctx.lineWidth = 0.9;
    ctx.stroke();

    // Orbiting neon micro-nodes around the outer aura
    for (const nd of NODES) {
      const a = nd.a + ph * nd.spd;
      const nr = R * (nd.rMul + Math.sin(t * 1.8 + nd.ph) * 0.03 + reactive * 0.08);
      const nx = CX + Math.cos(a) * nr;
      const ny = CY + Math.sin(a) * nr;
      const gs = nd.size * 7.5;
      ctx.globalAlpha = 0.45 + p.glow * 0.30;
      ctx.drawImage(sprites[nd.ci], nx - gs * 0.5, ny - gs * 0.5, gs, gs);
      ctx.globalAlpha = 0.9;
      ctx.fillStyle = mixColor(nd.ci, 0.95);
      ctx.beginPath();
      ctx.arc(nx, ny, nd.size, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  // ---------------------------------------------------------------- loop (state-adaptive FPS cap)
  let rafId = 0, timerId = 0, last = 0, tStart = performance.now(), running = false;
  let lastFrameAt = 0, avgFrameMs = 0, lastFps = 0;

  function targetFrameMs() {
    return 1000 / (STATE_FPS[S.state] || FPS);
  }
  function cancelScheduled() {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    if (timerId) { clearTimeout(timerId); timerId = 0; }
  }
  function scheduleNext(delayMs) {
    if (!running) return;
    if (delayMs > 18) {
      timerId = setTimeout(() => {
        timerId = 0;
        if (running) rafId = requestAnimationFrame(frame);
      }, Math.max(0, Math.floor(delayMs - 4)));
    } else {
      rafId = requestAnimationFrame(frame);
    }
  }

  function frame(now) {
    rafId = 0;
    if (!running) return;
    const fms = targetFrameMs();
    const elapsed = now - last;
    if (elapsed < fms - 0.5) {
      scheduleNext(fms - elapsed);
      return;
    }
    const frameInterval = lastFrameAt ? (now - lastFrameAt) : elapsed;
    lastFrameAt = now;
    avgFrameMs = avgFrameMs ? (avgFrameMs * 0.85 + frameInterval * 0.15) : frameInterval;
    lastFps = avgFrameMs > 0 ? Math.min(FPS, 1000 / avgFrameMs) : 0;
    const dt = Math.min(elapsed / 1000, 0.25);
    last = now;
    updateAndRender(dt, (now - tStart) / 1000, now);
    scheduleNext(targetFrameMs());
  }

  function getPerf() {
    return {
      fps: running ? Number(lastFps.toFixed(1)) : 0,
      frameMs: running ? Number(avgFrameMs.toFixed(1)) : 0,
      running,
    };
  }
  function updateRunning() {
    const shouldRun = S.visiblePy && !document.hidden;
    if (shouldRun && !running) {
      running = true;
      last = performance.now();
      scheduleNext(0);
    } else if (!shouldRun && running) {
      running = false;
      cancelScheduled();
    }
  }
  document.addEventListener('visibilitychange', updateRunning);

  // ---------------------------------------------------------------- resize
  function resize() {
    W = Math.max(320, window.innerWidth);
    H = Math.max(240, window.innerHeight);
    canvas.width = W;   // pixelRatio 1: crisp & iGPU/CPU friendly
    canvas.height = H;
    CX = W * 0.5;
    CY = Math.max(130, H * 0.42);
    BASE_R = Math.max(64, Math.min(W * 0.20, H * 0.22, 148));
    if (!running) {
      const now = performance.now();
      updateAndRender(0.016, (now - tStart) / 1000, now);
    }
  }
  window.addEventListener('resize', resize);

  // ---------------------------------------------------------------- preview keys
  const DEMO = [
    ['user', 'Hey Urja, what can you do?'],
    ['urja', 'I can open allowlisted apps, search the web, write notes, and run research locally.'],
    ['user', 'Open Notepad.'],
    ['urja', 'Opening Notepad.'],
  ];
  let demoIdx = 0;
  const askInput = $('ask-input');
  $('ask').addEventListener('submit', (e) => {
    e.preventDefault();
    const text = askInput.value.trim();
    if (!text) return;
    askInput.value = '';
    api()?.ask(text);
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (document.activeElement === askInput) askInput.blur();
      if (shutdownSec > 0 || S.state === 'shutdown') api()?.cancel_shutdown?.();
      else if (S.state === 'writing') api()?.cancel_writing?.();
      return;
    }
    if (document.activeElement === askInput) {
      return;
    }
    if (e.key === ' ') {
      e.preventDefault();
      if (!e.repeat) api()?.toggle_listen?.();
      return;
    }
    if (e.key === '/' || e.key === 'Enter') { e.preventDefault(); askInput.focus(); return; }
    const key = e.key.toLowerCase();
    const map = { '1': 'idle', '2': 'listening', '3': 'thinking', '4': 'speaking', '5': 'action' };
    if (map[key]) setState(map[key]);
    else if (key === '6' || key === 'o') setOffline(!S.offline);
    else if (key === 'l') setBrain(S.brain === 'LOCAL' ? 'CLOUD' : 'LOCAL');
    else if (key === 't') { setTranscript(...DEMO[demoIdx % DEMO.length]); demoIdx++; }
    else if (key === 'h' || key === '?') $('help').classList.toggle('hidden');
  });

  // ---------------------------------------------------------------- window buttons / bridge
  const api = () => (window.pywebview && window.pywebview.api) || null;
  $('btn-min').addEventListener('click', (e) => { e.currentTarget.blur(); api()?.minimize(); });
  $('btn-close').addEventListener('click', (e) => { e.currentTarget.blur(); api()?.close(); });
  $('btn-quit')?.addEventListener('click', (e) => { e.currentTarget.blur(); api()?.quit?.(); });
  $('btn-mic').addEventListener('click', (e) => { e.currentTarget.blur(); api()?.toggle_listen?.(); });

  window.urja = {
    setState, setOffline, setBrain, setLevel, setTranscript, setVisible,
    replyBegin, replyAppend, replyEnd, replyDiscard, setNotice, setSpeechReady,
    setWakeStatus, setWritingProgress, setResearchProgress, setShutdownCountdown, getPerf,
  };

  function announceReady() {
    api()?.ready?.('(2D Aurora Core, zero-WebGL)');
  }
  if (window.pywebview && window.pywebview.api) announceReady();
  else window.addEventListener('pywebviewready', announceReady);

  resize();
  updateRunning();
})();
