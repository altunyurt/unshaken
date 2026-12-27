// ==UserScript==
// @name         Unshaken - YouTube Video Stabilizer
// @namespace    https://github.com/altunyurt/unshaken
// @version      6.7
// @description  Analyses buffered video ahead of playback and fixes the jitter on the fly. Ctrl+Alt+Shift+S toggle, +D debug, +L log.
// @match        *://*.youtube.com/*
// @require      https://cdn.jsdelivr.net/npm/mediabunny@1.66.5/dist/bundles/mediabunny.min.cjs
// @run-at       document-start
// @grant        none
// ==/UserScript==

(function () {
  "use strict";

  const CONFIG = {
    enabled: false,
    debug: false,
    W: 128,
    H: 64,
    windowMs: 300, // lookahead and lookbehind
    maxAhead: 10, // seconds analysed ahead of playback
    maxQueueMB: 40,
    smoothJumps: true, // also spread out sharp one-way jumps and stepped pans
    jumpDeadzone: 0.15, // sample px of deviation left alone
    straightness: 0.5,
    minTravel: 1.0,
    noiseGate: 0.15,
    heldDiff: 0.5,
    flatVar: 4,
    cutPx: 20,
    minNcc: 0.7,
    minQuadNcc: 0.6,
    goodNcc: 0.8,
    maxLowConfStep: 10,
    maxShiftPercent: 5,
    bridgeFrames: 3, // failed matches skipped over before giving up
    zoom: 1.0, // 1 keeps the original size
    drawMode: "css", // "css" moves the video itself; "canvas" redraws it
    cssLead: 1, // css mode: frames to look ahead (try 0 or 2)
    exactSync: false, // true matches frames by content: accurate but costly
    minShift: 0.25, // sample px; smaller corrections are not worth a redraw
  };

  const clamp = (v, lim) => Math.max(-lim, Math.min(lim, v));

  // ---------- FFT (tables built once per size) ----------
  function makeFFT(n) {
    const cos = new Float64Array(n),
      sin = new Float64Array(n),
      rev = new Uint32Array(n);
    const bits = Math.log2(n) | 0;
    for (let i = 0; i < n; i++) {
      cos[i] = Math.cos((-2 * Math.PI * i) / n);
      sin[i] = Math.sin((-2 * Math.PI * i) / n);
      let r = 0;
      for (let b = 0; b < bits; b++) r = (r << 1) | ((i >> b) & 1);
      rev[i] = r;
    }
    return function (re, im, inv) {
      for (let i = 0; i < n; i++) {
        const j = rev[i];
        if (j > i) {
          let t = re[i];
          re[i] = re[j];
          re[j] = t;
          t = im[i];
          im[i] = im[j];
          im[j] = t;
        }
      }
      for (let len = 2; len <= n; len <<= 1) {
        const half = len >> 1,
          step = n / len;
        for (let i = 0; i < n; i += len) {
          for (let k = 0; k < half; k++) {
            const c = cos[k * step],
              s = inv ? -sin[k * step] : sin[k * step];
            const a = i + k,
              b = a + half;
            const tr = re[b] * c - im[b] * s,
              ti = re[b] * s + im[b] * c;
            re[b] = re[a] - tr;
            im[b] = im[a] - ti;
            re[a] += tr;
            im[a] += ti;
          }
        }
      }
      if (inv) {
        for (let i = 0; i < n; i++) {
          re[i] /= n;
          im[i] /= n;
        }
      }
    };
  }

  const W = CONFIG.W,
    H = CONFIG.H;
  const fftRow = makeFFT(W),
    fftCol = makeFFT(H);
  const rowRe = new Float64Array(W),
    rowIm = new Float64Array(W),
    colRe = new Float64Array(H),
    colIm = new Float64Array(H);

  function fft2D(re, im, inv) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        rowRe[x] = re[y * W + x];
        rowIm[x] = im[y * W + x];
      }
      fftRow(rowRe, rowIm, inv);
      re.set(rowRe, y * W);
      im.set(rowIm, y * W);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        colRe[y] = re[y * W + x];
        colIm[y] = im[y * W + x];
      }
      fftCol(colRe, colIm, inv);
      for (let y = 0; y < H; y++) {
        re[y * W + x] = colRe[y];
        im[y * W + x] = colIm[y];
      }
    }
  }

  const hann = (n) =>
    Float64Array.from(
      { length: n },
      (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)),
    );
  const WIN_X = hann(W),
    WIN_Y = hann(H);

  function spectrum(luma) {
    const re = new Float64Array(W * H),
      im = new Float64Array(W * H);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        re[y * W + x] = luma[y * W + x] * WIN_X[x] * WIN_Y[y];
    fft2D(re, im, false);
    return { re, im };
  }

  function subPix(a, b, c) {
    const d = 2 * (a - 2 * b + c);
    return d < -1e-6 ? clamp((a - c) / d, 0.5) : 0;
  }

  // Returns up to three candidate shifts
  function phaseCorrelate(A, B) {
    const re = new Float64Array(W * H),
      im = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const pr = A.re[i] * B.re[i] + A.im[i] * B.im[i];
      const pi = A.im[i] * B.re[i] - A.re[i] * B.im[i];
      const mag = Math.sqrt(Math.sqrt(pr * pr + pi * pi) + 1e-9);
      re[i] = pr / mag;
      im[i] = pi / mag;
    }
    fft2D(re, im, true);

    const at = (x, y) => re[((y + H) % H) * W + ((x + W) % W)];
    const found = [],
      peaks = [];
    for (let k = 0; k < 3; k++) {
      let best = -Infinity,
        bx = 0,
        by = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const v = re[y * W + x];
          if (v <= best) continue;
          const near = found.some((f) => {
            const ddx = Math.min(Math.abs(x - f.x), W - Math.abs(x - f.x));
            const ddy = Math.min(Math.abs(y - f.y), H - Math.abs(y - f.y));
            return ddx * ddx + ddy * ddy <= 16;
          });
          if (near) continue;
          best = v;
          bx = x;
          by = y;
        }
      }
      const sx = subPix(at(bx - 1, by), at(bx, by), at(bx + 1, by));
      const sy = subPix(at(bx, by - 1), at(bx, by), at(bx, by + 1));
      found.push({ x: bx, y: by });
      peaks.push({
        dx: -((bx > W / 2 ? bx - W : bx) + sx),
        dy: -((by > H / 2 ? by - H : by) + sy),
      });
    }
    return peaks;
  }

  // Correlation of the aligned frames, overall (c) and per quadrant (minQ).
  // Flat quadrants are ignored and one disagreeing quadrant is tolerated.
  function nccScore(A, B, sx, sy) {
    const ix = Math.floor(sx),
      iy = Math.floor(sy),
      fx = sx - ix,
      fy = sy - iy;
    const sums = Array.from({ length: 5 }, () => [0, 0, 0, 0, 0, 0]);
    for (let y = 2; y < H - 2; y++) {
      for (let x = 2; x < W - 2; x++) {
        const X = x + ix,
          Y = y + iy;
        if (X < 0 || Y < 0 || X >= W - 1 || Y >= H - 1) continue;
        const i = Y * W + X;
        const b =
          B[i] * (1 - fx) * (1 - fy) +
          B[i + 1] * fx * (1 - fy) +
          B[i + W] * (1 - fx) * fy +
          B[i + W + 1] * fx * fy;
        const a = A[y * W + x];
        const q = (x >= W >> 1 ? 1 : 0) + (y >= H >> 1 ? 2 : 0);
        const s = sums[q];
        s[0] += a;
        s[1] += b;
        s[2] += a * a;
        s[3] += b * b;
        s[4] += a * b;
        s[5]++;
      }
    }
    for (let q = 0; q < 4; q++)
      for (let k = 0; k < 6; k++) sums[4][k] += sums[q][k];
    const corr = ([a, b, aa, bb, ab, n]) => {
      if (n < 16) return null;
      const va = aa / n - (a / n) ** 2,
        vb = bb / n - (b / n) ** 2;
      if (va < CONFIG.flatVar || vb < CONFIG.flatVar) return null;
      return (ab / n - (a / n) * (b / n)) / Math.sqrt(va * vb);
    };
    const c = corr(sums[4]) ?? -1;
    const quads = sums
      .slice(0, 4)
      .map(corr)
      .filter((v) => v !== null)
      .sort((a, b) => a - b);
    const minQ = quads.length >= 3 ? quads[1] : (quads[0] ?? c);
    return { c, minQ };
  }

  // 2x supersampled frame averaged down to W x H luma, to limit aliasing
  function getLuma(rgba) {
    const out = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let sum = 0;
        for (let j = 0; j < 2; j++) {
          for (let i = 0; i < 2; i++) {
            const p = ((y * 2 + j) * W * 2 + x * 2 + i) * 4;
            sum += rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29;
          }
        }
        out[y * W + x] = sum / 1024;
      }
    }
    return out;
  }

  function isHeld(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
    return sum / a.length < CONFIG.heldDiff;
  }

  // Deviation from a smoothly moving camera (bell-weighted line fit)
  function smoothed(near, entry, axis) {
    let sw = 0,
      st = 0,
      sv = 0,
      stt = 0,
      stv = 0;
    for (const e of near) {
      const t = (e.t - entry.t) / CONFIG.windowMs;
      const w = Math.exp(-4 * t * t);
      sw += w;
      st += w * t;
      sv += w * e[axis];
      stt += w * t * t;
      stv += w * t * e[axis];
    }
    const den = sw * stt - st * st;
    const slope = Math.abs(den) > 1e-9 ? (sw * stv - st * sv) / den : 0;
    const dev = entry[axis] - (sv - slope * st) / sw;
    const limit =
      (CONFIG.maxShiftPercent / 100) * (axis === "x" ? CONFIG.W : CONFIG.H);
    if (Math.abs(dev) > 3 * limit) return 0;
    return clamp(
      Math.sign(dev) * Math.max(0, Math.abs(dev) - CONFIG.jumpDeadzone),
      limit,
    );
  }

  // Correction for one queued frame, using the frames before and after it
  function correction(entry, axis) {
    const near = [];
    for (let i = indexAt(entry.t - CONFIG.windowMs); i < entries.length; i++) {
      if (entries[i].t > entry.t + CONFIG.windowMs) break;
      if (entries[i].segment === entry.segment) near.push(entries[i]);
    }
    const jump = () => (CONFIG.smoothJumps ? smoothed(near, entry, axis) : 0);
    let net = 0,
      travel = 0,
      reversals = 0,
      prev = 0,
      st = 0,
      sv = 0,
      stt = 0,
      stv = 0;
    for (let i = 0; i < near.length; i++) {
      const t = near[i].t - entry.t,
        v = near[i][axis];
      st += t;
      sv += v;
      stt += t * t;
      stv += t * v;
      if (!i) continue;
      const move = v - near[i - 1][axis];
      if (!move) continue;
      net += move;
      travel += Math.abs(move);
      if (prev && Math.sign(move) !== prev) reversals++;
      prev = Math.sign(move);
    }
    if (!reversals || travel < CONFIG.minTravel) return jump();
    if (Math.abs(net) > CONFIG.straightness * travel) return jump();
    // Line through the window = intended camera movement
    const n = near.length,
      den = n * stt - st * st;
    const slope = Math.abs(den) > 1e-9 ? (n * stv - st * sv) / den : 0;
    const dev = entry[axis] - (sv - slope * st) / n;
    const limit = (CONFIG.maxShiftPercent / 100) * (axis === "x" ? W : H);
    return Math.abs(dev) > 3 * limit ? 0 : clamp(dev, limit);
  }

  // Analyse the current frame and return a short status
  function measure(curr, now) {
    if (!prevLuma) {
      prevLuma = curr;
      prevSpec = spectrum(curr);
      return null;
    }
    // Repeated drawing: keep the reference so slow movement can add up
    if (isHeld(prevLuma, curr)) return null;
    // A held drawing that already failed must not count as another failure
    if (failed && isHeld(failed, curr)) return null;

    const spec = spectrum(curr);
    let best = null;
    for (const pk of phaseCorrelate(prevSpec, spec)) {
      const score = nccScore(prevLuma, curr, pk.dx, pk.dy);
      const mag = Math.abs(pk.dx) + Math.abs(pk.dy);
      // On near-ties (repeating patterns) prefer the smaller shift
      if (
        !best ||
        score.c > best.c + 0.02 ||
        (score.c > best.c - 0.02 && mag < best.mag)
      )
        best = { ...pk, ...score, mag };
      if (best.c >= 0.95) break;
    }
    const { dx, dy, c, minQ } = best;
    const small =
      Math.abs(dx) <= CONFIG.maxLowConfStep &&
      Math.abs(dy) <= CONFIG.maxLowConfStep;
    const confident =
      c >= CONFIG.minNcc &&
      minQ >= CONFIG.minQuadNcc &&
      (c >= CONFIG.goodNcc || small);
    const bigJump = Math.abs(dx) > CONFIG.cutPx || Math.abs(dy) > CONFIG.cutPx;
    const result = { dx, dy, c, minQ, state: "skip" };

    if (!confident || bigJump) {
      // Keep the last good reference, so one blurred or flashing frame
      // does not split a shake in two
      result.state = "skip";
      failed = curr;
      if (++fails <= CONFIG.bridgeFrames) return result;
      segment++; // still no match: treat as a new shot
      result.state = "cut";
    }
    const lost = fails > 0 && result.state === "cut";
    fails = 0;
    failed = null;
    prevLuma = curr;
    prevSpec = spec;
    if (lost) return result;
    path.x += Math.abs(dx) < CONFIG.noiseGate ? 0 : dx;
    path.y += Math.abs(dy) < CONFIG.noiseGate ? 0 : dy;
    result.state = "ok";
    return result;
  }

  // ---------- catch and split the chunks (MP4 only) ----------
  let fragments = [],
    queuedBytes = 0,
    init = null,
    head = [],
    moof = null;
  let tail = new Uint8Array(0),
    mime = "",
    error = "";
  let prevSpec = null,
    prevLuma = null,
    path = { x: 0, y: 0 },
    segment = 0;
  let entries = []; // { t (ms), x, y, segment }, sorted by time
  let decoder = null,
    needKey = true,
    pending = null,
    lastEnd = null;
  let generation = 0,
    busy = false,
    fails = 0,
    failed = null;

  function join(list) {
    const out = new Uint8Array(list.reduce((n, a) => n + a.length, 0));
    let at = 0;
    for (const a of list) {
      out.set(a, at);
      at += a.length;
    }
    return out;
  }

  function breakRun() {
    prevSpec = prevLuma = null;
    fails = 0;
    failed = null;
    segment++;
    needKey = true;
  }

  function newDecoder() {
    if (decoder && decoder.state !== "closed") decoder.close();
    decoder = null;
    pending = null;
    generation++;
    breakRun();
  }

  function resetStream() {
    fragments = [];
    queuedBytes = 0;
    init = moof = null;
    head = [];
    tail = new Uint8Array(0);
    entries = [];
    lastEnd = null;
    error = "";
    newDecoder();
  }

  // Split the byte stream into the init segment and moof+mdat fragments
  function feed(data, offset) {
    tail = join([tail, data]);
    let at = 0;
    while (tail.length - at >= 8) {
      const view = new DataView(tail.buffer, tail.byteOffset + at);
      let size = view.getUint32(0);
      if (size === 1) {
        if (tail.length - at < 16) break;
        size = view.getUint32(8) * 2 ** 32 + view.getUint32(12);
      }
      if (size < 8 || tail.length - at < size) break;
      const type = String.fromCharCode(...tail.subarray(at + 4, at + 8));
      const box = tail.slice(at, at + size);
      at += size;
      if (type === "ftyp") head = [box];
      else if (type === "moov") {
        init = join([...head, box]);
      } else if (type === "moof") moof = box;
      else if (type === "mdat" && moof && init) {
        fragments.push({ init, data: join([moof, box]), offset });
        queuedBytes += moof.length + box.length;
        moof = null;
        while (queuedBytes > CONFIG.maxQueueMB * 1e6)
          queuedBytes -= fragments.shift().data.length;
      }
    }
    tail = tail.slice(at);
  }

  const types = new WeakMap();
  const addSourceBuffer = MediaSource.prototype.addSourceBuffer;
  MediaSource.prototype.addSourceBuffer = function (type) {
    const buffer = addSourceBuffer.call(this, type);
    types.set(buffer, type);
    if (type.startsWith("video/")) resetStream();
    return buffer;
  };
  const appendBuffer = SourceBuffer.prototype.appendBuffer;
  SourceBuffer.prototype.appendBuffer = function (data) {
    try {
      const type = types.get(this) || "";
      if (type.startsWith("video/")) {
        mime = type;
        if (type.startsWith("video/mp4")) {
          const view = ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
          feed(view.slice(), this.timestampOffset);
        }
      }
    } catch (e) {
      error = String(e);
    }
    return appendBuffer.call(this, data);
  };
  const abort = SourceBuffer.prototype.abort;
  SourceBuffer.prototype.abort = function () {
    if ((types.get(this) || "").startsWith("video/")) {
      tail = new Uint8Array(0); // half-received boxes are now useless
      moof = null;
    }
    return abort.call(this);
  };

  // ---------- decode and analyse ahead ----------
  const small = new OffscreenCanvas(CONFIG.W * 2, CONFIG.H * 2);
  const ctx = small.getContext("2d", {
    willReadFrequently: true,
    alpha: false,
  });

  function indexAt(t) {
    let lo = 0,
      hi = entries.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (entries[mid].t < t) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  function onFrame(frame, offset) {
    const t = (frame.timestamp / 1e6 + offset) * 1000;
    ctx.drawImage(frame, 0, 0, CONFIG.W * 2, CONFIG.H * 2);
    frame.close();
    const luma = getLuma(
      ctx.getImageData(0, 0, CONFIG.W * 2, CONFIG.H * 2).data,
    );
    const r = measure(luma);
    const i = indexAt(t - 10);
    let old = 0;
    while (entries[i + old] && entries[i + old].t <= t + 10) old++;
    entries.splice(i, old, {
      t,
      x: path.x,
      y: path.y,
      segment,
      r,
      thumb: thumbnail(luma),
    });
  }

  async function parse(fragment) {
    const { Input, BlobSource, ALL_FORMATS, EncodedPacketSink } = Mediabunny;
    const input = new Input({
      source: new BlobSource(new Blob([fragment.init, fragment.data])),
      formats: ALL_FORMATS,
    });
    const track = await input.getPrimaryVideoTrack();
    const packets = [];
    for await (const p of new EncodedPacketSink(track).packets())
      packets.push(p);
    const times = packets.map((p) => p.timestamp + fragment.offset);
    return {
      fragment,
      packets,
      config: await track.getDecoderConfig(),
      start: Math.min(...times),
      end: Math.max(...times),
    };
  }

  let decoderInit = null,
    decoderOffset = 0;

  async function work(video) {
    if (busy || !CONFIG.enabled) return;
    busy = true;
    const mine = generation;
    try {
      if (!pending && fragments.length) {
        const fragment = fragments.shift();
        queuedBytes -= fragment.data.length;
        const parsed = await parse(fragment);
        if (mine !== generation) return;
        pending = parsed;
      }
      if (!pending) return;
      const { fragment, packets, config, start, end } = pending;
      const now = video.currentTime;
      if (end < now - 1) {
        pending = null; // already played
        needKey = true;
        return;
      }
      if (start > now + CONFIG.maxAhead) return;
      pending = null;
      if (
        !decoder ||
        decoder.state === "closed" ||
        decoderInit !== fragment.init
      ) {
        newDecoder();
        decoderInit = fragment.init;
        const current = generation;
        decoder = new VideoDecoder({
          output: (f) => {
            if (current !== generation) return f.close();
            onFrame(f, decoderOffset);
          },
          error: (e) => (error = e.message),
        });
        decoder.configure(config);
      } else if (lastEnd !== null && Math.abs(start - lastEnd) > 0.5) {
        breakRun();
      }
      const current = generation;
      decoderOffset = fragment.offset;
      lastEnd = end;
      for (const packet of packets) {
        if (needKey && packet.type !== "key") continue;
        needKey = false;
        while (current === generation && decoder.decodeQueueSize > 2)
          await new Promise((r) => setTimeout(r, 4));
        if (current !== generation) return;
        decoder.decode(packet.toEncodedVideoChunk());
      }
    } catch (e) {
      error = String(e.message || e);
    } finally {
      busy = false;
    }
  }

  // ---------- apply during playback ----------
  let video = null,
    info = null,
    output = null,
    shown = "";
  const snapshot = document.createElement("canvas");
  const hooked = new WeakSet();
  let freezes = [],
    lastWall = 0;

  // 4x4 block averages with the mean removed
  function thumbnail(luma) {
    const w = CONFIG.W / 4,
      out = new Float32Array(w * (CONFIG.H / 4));
    for (let y = 0; y < CONFIG.H; y++)
      for (let x = 0; x < CONFIG.W; x++)
        out[(y >> 2) * w + (x >> 2)] += luma[y * CONFIG.W + x] / 16;
    const mean = out.reduce((a, v) => a + v, 0) / out.length;
    return out.map((v) => v - mean);
  }

  // Which analysed frame is the video showing right now?
  function identify(near, time) {
    ctx.drawImage(snapshot, 0, 0, CONFIG.W * 2, CONFIG.H * 2);
    const live = thumbnail(
      getLuma(ctx.getImageData(0, 0, CONFIG.W * 2, CONFIG.H * 2).data),
    );
    let best = null,
      bestScore = Infinity;
    for (const e of near) {
      let sum = 0;
      for (let i = 0; i < live.length; i++)
        sum += Math.abs(live[i] - e.thumb[i]);
      // Repeated drawings look alike: prefer the one closest in time
      const score = sum / live.length + Math.abs(e.t - time) / 500;
      if (score < bestScore) {
        best = e;
        bestScore = score;
      }
    }
    return best;
  }

  function idle() {
    if (!video) return;
    if (output) output.style.display = "none";
    video.style.opacity = "";
    video.style.transform = CONFIG.enabled ? `scale(${CONFIG.zoom})` : "";
    shown = "0 0";
  }

  // The frame and its offset are painted together, so they cannot drift apart
  function draw(source, x, y) {
    const w = video.videoWidth,
      h = video.videoHeight;
    if (!output) {
      output = document.createElement("canvas");
      output.style.cssText = "position:absolute;pointer-events:none";
    }
    if (output.width !== w || output.height !== h) {
      output.width = w;
      output.height = h;
    }
    const dw = w * CONFIG.zoom,
      dh = h * CONFIG.zoom;
    const g = output.getContext("2d", { alpha: false });
    // Unshifted copy underneath, so the edges are not black
    g.drawImage(source, 0, 0, w, h);
    g.drawImage(source, (w - dw) / 2 + x * dw, (h - dh) / 2 + y * dh, dw, dh);
    const fit = Math.min(video.clientWidth / w, video.clientHeight / h);
    Object.assign(output.style, {
      display: "block",
      left: video.offsetLeft + (video.clientWidth - w * fit) / 2 + "px",
      top: video.offsetTop + (video.clientHeight - h * fit) / 2 + "px",
      width: w * fit + "px",
      height: h * fit + "px",
    });
    if (output.parentElement !== video.parentElement)
      video.parentElement.appendChild(output);
    video.style.transform = "";
    video.style.opacity = "0";
  }

  // Shift the video element itself: it can never show a stale picture
  function move(t) {
    const target = t + CONFIG.cssLead * 41.7;
    const entry = entries[indexAt(target - 21)];
    let x = 0,
      y = 0;
    if (entry && Math.abs(entry.t - target) < 42) {
      const fit = Math.min(
        video.clientWidth / video.videoWidth,
        video.clientHeight / video.videoHeight,
      );
      x =
        -(correction(entry, "x") / CONFIG.W) *
        video.videoWidth *
        fit *
        CONFIG.zoom;
      y =
        -(correction(entry, "y") / CONFIG.H) *
        video.videoHeight *
        fit *
        CONFIG.zoom;
    }
    if (output) output.style.display = "none";
    video.style.opacity = "";
    video.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) scale(${CONFIG.zoom})`;
    shown = `${x.toFixed(1)} ${y.toFixed(1)}px`;
  }

  function apply(_, meta) {
    video.requestVideoFrameCallback(apply);
    if (!CONFIG.enabled) return;
    const t = meta.mediaTime * 1000;
    // Record gaps between displayed frames, to locate freezes
    const gap = meta.presentationTime - lastWall;
    lastWall = meta.presentationTime;
    if (gap > 120 && gap < 3000) {
      freezes.push(
        `${(t / 1000).toFixed(2)}s  gap ${gap.toFixed(0)}ms  shift ${shown}`,
      );
      if (freezes.length > 40) freezes.shift();
    }
    if (CONFIG.drawMode === "css") return move(t);
    const near = [];
    for (
      let i = indexAt(t - 200);
      i < entries.length && entries[i].t <= t + 200;
      i++
    )
      near.push(entries[i]);
    const shaking = near.some(
      (e) =>
        Math.abs(correction(e, "x")) + Math.abs(correction(e, "y")) >
        CONFIG.minShift,
    );
    if (!shaking) return idle();
    let entry,
      source = video;
    if (CONFIG.exactSync) {
      // Copy the frame once: the video can advance while we are still working
      if (
        snapshot.width !== video.videoWidth ||
        snapshot.height !== video.videoHeight
      ) {
        snapshot.width = video.videoWidth;
        snapshot.height = video.videoHeight;
      }
      snapshot.getContext("2d", { alpha: false }).drawImage(video, 0, 0);
      source = snapshot;
      entry = identify(near, t);
    } else {
      // Nearest analysed frame by timestamp: no pixel readback
      entry = near.reduce((a, e) =>
        Math.abs(e.t - t) < Math.abs(a.t - t) ? e : a,
      );
    }
    const x = -correction(entry, "x") / CONFIG.W,
      y = -correction(entry, "y") / CONFIG.H;
    draw(source, x, y);
    shown = `${(x * 100).toFixed(1)}% ${(y * 100).toFixed(1)}%  sync ${(entry.t - t).toFixed(0)}ms`;
  }

  setInterval(() => {
    const found = document.querySelector("video.html5-main-video");
    if (!found) return;
    video = found;
    if (!hooked.has(found)) {
      hooked.add(found);
      found.requestVideoFrameCallback(apply);
      found.addEventListener("seeking", () => {
        idle(); // do not leave an old frame on screen
        const t = found.currentTime,
          b = found.buffered;
        for (let i = 0; i < b.length; i++)
          if (t >= b.start(i) && t <= b.end(i)) return;
        fragments = []; // new data will be appended for the target
        queuedBytes = 0;
        pending = null;
        needKey = true;
      });
    }
    if (!info) {
      info = document.createElement("div");
      info.style.cssText =
        "position:fixed;left:8px;bottom:8px;z-index:99999;white-space:pre;" +
        "color:#fff;background:#000c;padding:6px;font:13px monospace";
      document.body.appendChild(info);
    }
    info.style.display = CONFIG.debug ? "block" : "none";
    const ahead = entries.length
      ? (entries[entries.length - 1].t / 1000 - video.currentTime).toFixed(1)
      : "-";
    info.textContent =
      `${CONFIG.enabled ? "ON" : "OFF"}  ${mime || "no video caught"}\n` +
      `analysed ${ahead} s ahead  offset ${shown}` +
      (mime && !mime.startsWith("video/mp4")
        ? "\nWebM is not supported yet"
        : "") +
      (error ? `\nerror ${error}` : "");
  }, 250);

  // Several fragments may be needed per tick, so this runs more often
  setInterval(() => video && work(video), 30);

  window.addEventListener("keydown", (e) => {
    if (!e.altKey || !e.ctrlKey || !e.shiftKey) return;
    if (e.key.toLowerCase() === "s") {
      CONFIG.enabled = !CONFIG.enabled;
      idle();
    } else if (e.key.toLowerCase() === "l" && video) {
      const now = video.currentTime * 1000;
      const rows = entries
        .filter((n) => n.r && Math.abs(n.t - now) < 4000)
        .map((n) =>
          [
            (n.t / 1000).toFixed(2),
            n.r.dx.toFixed(2),
            n.r.dy.toFixed(2),
            n.r.c.toFixed(2),
            n.r.minQ.toFixed(2),
            n.r.state,
            correction(n, "x").toFixed(2),
            correction(n, "y").toFixed(2),
          ].join("\t"),
        );
      console.log("[stabilizer]\n" + rows.join("\n"));
      console.log("[freezes]\n" + (freezes.join("\n") || "none"));
    } else if (e.key.toLowerCase() === "d") CONFIG.debug = !CONFIG.debug;
    else return;
    e.preventDefault();
  });
})();
