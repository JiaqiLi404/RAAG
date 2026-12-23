/* RAAG project page: what each screen does when it becomes the current one.
   Data: window.RAAG_DATA from assets/data.js (written by website/build_assets.py). */
{
  const D = window.RAAG_DATA || { examples: [] };
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
  // phones and tablets draw lighter: fewer canvas pixels and at most 30 frames a second
  const LITE = matchMedia('(pointer: coarse)').matches || innerWidth <= 600;
  const due = (o, now, ms = 32) => { if (!LITE) return true; if (now - (o.t || 0) < ms) return false; o.t = now; return true; };
  const EX = Object.fromEntries(D.examples.map(e => [e.key, e]));
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const safe = (name, fn) => { try { fn(); } catch (err) { console.error('[raag]', name, err); } };
  const hooks = {};
  const hook = (id, h) => { (hooks[id] = hooks[id] || []).push(h); };
  const play = v => { if (!v || RM) return; const p = v.play(); if (p && p.catch) p.catch(() => {}); };
  // clips that start together; each holds its last frame until all have ended, then all start again
  function clipSet(figs) {
    const vids = figs.map(f => $('video', f));
    let token = 0;
    function start() {
      const my = ++token;
      let left = vids.length;
      figs.forEach(f => f.classList.remove('done'));
      vids.forEach((v, j) => {
        v.preload = 'auto'; try { v.currentTime = 0; } catch (err) { /* not loaded */ }
        v.onended = () => { if (my !== token) return; figs[j].classList.add('done'); if (--left === 0) setTimeout(() => { if (my === token) start(); }, 1700); };
        play(v);
      });
    }
    function stop() { token++; vids.forEach(v => v.pause()); }
    return { start, stop };
  }
  const ease = x => x * x * (3 - 2 * x);
  const rng = seed => () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const shuffle = (a, r) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  const fit = (cv, cap = 2) => { const r = cv.getBoundingClientRect(), dpr = Math.min(cap, devicePixelRatio || 1);
    cv._w = r.width; cv._h = r.height; cv._dpr = dpr; cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr)); };
  const sprite = new Image();
  if (D.wall) sprite.src = D.wall.src;

  /* ── 1 hero: the memory wall; the pointer (or a slow drift) lights up the nearest episodes ── */
  safe('wall', () => {
    const W = D.wall, cv = $('#wall');
    if (!W || !cv) return;
    const ctx = cv.getContext('2d'), n = W.n, r = rng(11);
    const order = shuffle([...Array(n).keys()], r);
    const rank = new Float32Array(n);
    shuffle([...Array(n).keys()], r).forEach((idx, k) => { rank[idx] = k / n; });
    let on = false, raf = 0, t0 = 0, px = 0, py = 0, has = false;
    const hero = $('#top'), pulses = new Map();
    let nextPulse = 3.4;
    hero.addEventListener('pointermove', e => { const b = cv.getBoundingClientRect(); px = e.clientX - b.left; py = e.clientY - b.top; has = e.pointerType === 'mouse'; });
    hero.addEventListener('pointerleave', () => { has = false; });
    const wallRO = new ResizeObserver(() => fit(cv, LITE ? 1 : 2)), tick = {};
    wallRO.observe(cv);
    function draw(now) {
      raf = on && !RM ? requestAnimationFrame(draw) : 0;
      if (!sprite.complete || !sprite.naturalWidth || !cv._w) { if (on && !raf) raf = requestAnimationFrame(draw); return; }
      if (!due(tick, now, 48)) return;
      if (!t0) t0 = now;
      const t = RM ? 60 : (now - t0) / 1000, w = cv._w, h = cv._h;
      ctx.setTransform(cv._dpr, 0, 0, cv._dpr, 0, 0);
      ctx.globalAlpha = 1; ctx.fillStyle = '#07080b'; ctx.fillRect(0, 0, w, h);
      const tw = Math.max(70, Math.min(124, w / 14)), th = tw * .75, sx = tw + 4, sy = th + 4;
      const dx = t * 7, dy = t * 3.2, c0 = Math.floor(dx / sx), r0 = Math.floor(dy / sy), ox = dx - c0 * sx, oy = dy - r0 * sy;
      const qx = has ? px : w * (.68 + .19 * Math.sin(t * .21)), qy = has ? py : h * (.5 + .3 * Math.sin(t * .29 + 1.3));
      if (t > nextPulse) { pulses.set(`${c0 + 2 + Math.floor(r() * (w / sx - 3))},${r0 + 1 + Math.floor(r() * (h / sy - 2))}`, t); nextPulse = t + .55 + r() * .6; }
      const near = [];
      const cols = Math.ceil(w / sx) + 2, rows = Math.ceil(h / sy) + 2;
      for (let rr = 0; rr < rows; rr++) for (let cc = 0; cc < cols; cc++) {
        const gc = cc + c0, gr = rr + r0, idx = order[((gr * 31 + gc) % n + n) % n];
        const x = cc * sx - ox - sx / 2, y = rr * sy - oy - sy / 2;
        const appear = .25 + rank[idx] * 2.6, fa = Math.min(1, Math.max(0, (t - appear) / .4));
        if (fa <= 0) continue;
        const d = Math.hypot(x + tw / 2 - qx, y + th / 2 - qy), glow = Math.exp(-(d * d) / 72000);
        ctx.globalAlpha = fa * (.17 + .83 * glow);
        ctx.drawImage(sprite, (idx % W.cols) * W.tw, Math.floor(idx / W.cols) * W.th, W.tw, W.th, x, y, tw, th);
        const since = t - appear, pk = `${gc},${gr}`, pt = pulses.get(pk);
        const flash = since < .8 ? 1 - since / .8 : pt !== undefined && t - pt < 1.2 ? 1 - (t - pt) / 1.2 : 0;
        if (flash > 0) { ctx.globalAlpha = flash; ctx.strokeStyle = '#3ddc97'; ctx.lineWidth = 2; ctx.strokeRect(x + 1, y + 1, tw - 2, th - 2); }
        else if (pt !== undefined) pulses.delete(pk);
        if (near.length < 5 || d < near[4].d) { near.push({ x, y, d }); near.sort((a, b) => a.d - b.d); if (near.length > 5) near.pop(); }
      }
      near.forEach((m, i) => {
        const a = .95 - i * .15;
        ctx.globalAlpha = a; ctx.strokeStyle = '#4aa8ff'; ctx.lineWidth = i ? 1.5 : 2.5;
        ctx.strokeRect(m.x + 1, m.y + 1, tw - 2, th - 2);
        ctx.globalAlpha = a * .5; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(m.x + tw / 2, m.y + th / 2); ctx.stroke();
      });
      ctx.globalAlpha = 1; ctx.fillStyle = '#ffaa2b'; ctx.beginPath(); ctx.arc(qx, qy, 5, 0, 7); ctx.fill();
    }
    hook('top', { on() { on = true; if (!raf) raf = requestAnimationFrame(draw); }, off() { on = false; } });
    sprite.addEventListener('load', () => { if (on && !raf) raf = requestAnimationFrame(draw); });
  });

  /* The left clip is the remembered plant pot. The right clip is the pipe in the new task. */
  safe('demo', () => {
    const box = $('#demo'), video = $('video', box), button = $('button', box);
    const guide = $('.grasp-guide', box), route = $('.grasp-route', box), match = $('.grasp-match', box);
    let active = false, held = RM;
    const length = route.getTotalLength();
    const clamp = x => Math.max(0, Math.min(1, x));
    // Use the clip's clock so the markers stay aligned through pauses, buffering and loops.
    function draw(time) {
      if (!time && held) return; // The still poster shows both grasps.
      guide.setAttribute('opacity', clamp((4.8 - time) / .45));
      if (time >= 4.8) return;
      const progress = ease(clamp((time - 1) / 1.9));
      const { x, y } = route.getPointAtLength(length * progress);
      match.setAttribute('transform', `translate(${x} ${y}) rotate(${39 - 30 * progress})`);
    }
    if (video.requestVideoFrameCallback) {
      video.requestVideoFrameCallback(function frame(_, { mediaTime }) {
        draw(mediaTime);
        video.requestVideoFrameCallback(frame);
      });
    } else {
      let frame;
      function update() {
        draw(video.currentTime);
        if (!video.paused) frame = requestAnimationFrame(update);
      }
      video.addEventListener('play', () => { cancelAnimationFrame(frame); update(); });
    }

    function sync() {
      button.classList.toggle('paused', held);
      button.setAttribute('aria-label', held ? 'Play grasp animation' : 'Pause grasp animation');
      if (!active || held || document.hidden) video.pause();
      else video.play().catch(error => {
        if (error.name === 'NotAllowedError') { held = true; sync(); }
      });
    }
    button.hidden = false;
    button.addEventListener('click', () => { held = !held; sync(); });
    document.addEventListener('visibilitychange', sync);
    hook('top', { on() { active = true; sync(); }, off() { active = false; sync(); } });
  });

  /* ── 2 the problem: VLAs failing once the scene changes ── */
  safe('problem', () => {
    const keys = ['position', 'texture', 'distractor', 'failurebench', 'camera', 'robot'].filter(k => EX[k]);
    $('#fails').innerHTML = keys.map((k, i) => { const e = EX[k];
      return `<figure class="tile" data-a style="--i:${2 + i}"><video src="assets/ex/${k}/frozen.mp4" poster="assets/ex/${k}/frozen.jpg" muted loop playsinline preload="none" aria-label="Model alone, ${esc(e.change.toLowerCase())}: ${esc(e.frozen)}"></video>` +
        `<span class="tc"><b>✕</b> ${esc(e.change)}</span></figure>`; }).join('');
    const vids = () => $$('#fails video');
    hook('problem', { on() { vids().forEach(play); }, off() { vids().forEach(v => v.pause()); } });
  });

  /* ── 3 the insight: one can, many looks; the grasp relation never moves ── */
  safe('insight', () => {
    const bgs = $$('#morph .bg'), sks = $$('#morph .sk'), grip = $('#morph .grip');
    const BG = ['wood', 'pink', 'sky blue', 'yellow', 'turf', 'marble'], SK = ['red label', 'stripes', 'dots', 'brushed metal', 'wood grain'];
    let i = 0;
    const flip = (sel, text) => { const el = $(sel); el.textContent = text; el.classList.remove('flip'); void el.offsetWidth; el.classList.add('flip'); };
    const set = () => { const b = i % 6, s = (i * 3) % 5;
      bgs.forEach((g, k) => g.classList.toggle('on', k === b)); sks.forEach((g, k) => g.classList.toggle('on', k === s));
      flip('#bgName', BG[b]); flip('#skName', SK[s]); };
    grip.addEventListener('animationiteration', () => { i++; set(); });
    hook('insight', { on() { i = 0; set(); }, off() {} });
  });

  /* ── 6a what RAAG adds: remembered success | new episode it guided, the same arrow ── */
  safe('pairs', () => {
    const over = p => { const [ox, oy] = p.o.map(v => v * 100), [gx, gy] = p.g.map(v => v * 100), R = 3.6;
      const L = Math.hypot(gx - ox, gy - oy) || 1, ex = gx - (gx - ox) / L * R, ey = gy - (gy - oy) / L * R;
      return `<svg viewBox="0 0 100 100" aria-hidden="true"><line class="ln" x1="${ox}" y1="${oy}" x2="${ex}" y2="${ey}" pathLength="1" stroke="#4aa8ff" stroke-width="1.8" stroke-linecap="round"/>` +
        `<circle cx="${gx}" cy="${gy}" r="${R}" fill="none" stroke="#4aa8ff" stroke-width="1.6"/><circle cx="${ox}" cy="${oy}" r="2.6" fill="#ffaa2b" stroke="#fff" stroke-width=".9"/></svg>`; };
    const fig = (k, f, p, top, name) => `<figure><img src="assets/ex/${k}/${f}.jpg" alt="${esc(top)}: ${esc(name)}, close up" loading="lazy">${over(p)}<figcaption><b>${esc(top)}</b>${esc(name)}</figcaption></figure>`;
    const SETS = {
      pvObj: [['position', 'potted plant', 'pipe'], ['texture', 'ketchup bottle', '7up can'], ['distractor', 'hamburger', 'onion'], ['failurebench', 'hamburger', 'toppled watering can']]
        .map(([k, m, n]) => [k, 'Remembered', m, 'Guided', n]),
      pvModel: [['robot', 'Remembered · model A', 'bowl', 'Guided · model B', 'bowl'], ['simpler', 'Remembered · model C', 'eggplant', 'Guided · model D', 'eggplant']],
    };
    const views = Object.entries(SETS).map(([id, list]) => {
      const box = $('#' + id); if (!box) return null;
      list = list.filter(([k]) => EX[k] && EX[k].mem && EX[k].now);
      box.innerHTML = list.map(([k, mt, mn, nt, nn], i) => `<div class="ps${i ? '' : ' cur'}">${fig(k, 'mem', EX[k].mem, mt, mn)}${fig(k, 'now', EX[k].now, nt, nn)}</div>`).join('');
      return { slides: $$('.ps', box), i: 0 };
    }).filter(Boolean);
    let timer = 0;
    const step = () => views.forEach(v => { if (v.slides.length < 2) return; v.slides[v.i].classList.remove('cur'); v.i = (v.i + 1) % v.slides.length; v.slides[v.i].classList.add('cur'); });
    hook('why', { on() { if (!RM && !timer) timer = setInterval(step, 3400); }, off() { clearInterval(timer); timer = 0; } });
  });

  /* ── 5 method: remember (a success, with its relation per frame), recall (the five closest), guide ── */
  safe('method', () => {
    const M = D.method, R = D.recall;
    if (!M || !R) return;
    const stage = $('#stage'), tabs = $$('.steps button'), memVid = $('#memVid'), guideVid = $('#guideVid');
    const DUR = [7800, 7600, 8600], fps = 12, track = M.mem.track, nF = track.length;
    let step = 0, on = false, raf = 0, timers = [];
    const later = (ms, f) => timers.push(setTimeout(f, ms));
    const clear = () => { timers.forEach(clearTimeout); timers = []; };
    const P = p => [p[0] * 100, p[1] * 75];
    const arrow = (o, g, dash) => { const [ox, oy] = P(o), [gx, gy] = P(g), R0 = 2.3;
      const L = Math.hypot(gx - ox, gy - oy) || 1, ex = gx - (gx - ox) / L * R0, ey = gy - (gy - oy) / L * R0;
      return `<line class="${dash ? 'fade' : 'ln'}" x1="${ox}" y1="${oy}" x2="${ex}" y2="${ey}" pathLength="1" stroke="#4aa8ff" stroke-width=".75" stroke-linecap="round"${dash ? ' stroke-dasharray="1.6 1.3"' : ''}/>` +
        (dash ? `<circle class="pulse" cx="${gx}" cy="${gy}" r="${R0}" fill="none" stroke="#4aa8ff" stroke-width=".5"/>` : '') +
        `<circle class="fade" cx="${gx}" cy="${gy}" r="${R0}" fill="none" stroke="#4aa8ff" stroke-width=".7"${dash ? ' stroke-dasharray="1.2 .9"' : ''}/>` +
        `<circle cx="${ox}" cy="${oy}" r="1.35" fill="#ffaa2b" stroke="#fff" stroke-width=".4"/>`; };
    const qOv = $('#queryOv'), eOv = $('#endOv'), tOv = $('#targetOv'), ok = $('#guideOk');
    qOv.innerHTML = arrow(M.now.o, M.now.g);
    eOv.innerHTML = arrow(M.mem.o, M.mem.g);
    tOv.innerHTML = arrow(M.now.o, M.now.t, true);
    const lo = Math.min(...R.cands.map(c => c.D)), hi = Math.max(...R.cands.map(c => c.D));
    $('#cands').innerHTML = R.cands.map((c, i) => `<div class="cand${i ? '' : ' best'}" style="transition-delay:${(i * .12).toFixed(2)}s;--c:${(100 - (c.D - lo) / (hi - lo || 1) * 65).toFixed(0)}%">` +
      `<img src="${esc(c.img)}" alt="Remembered moment: ${esc(c.name)}"><span class="tagr">recalled</span>` +
      `<div class="cn"><b>${esc(c.name)}</b></div><div class="bar"><i></i></div></div>`).join('') +
      `<p class="cands-note">Closest moments among ${D.wall ? D.wall.n : 750} remembered successes: other objects, other scenes.</p>`;
    const cf = M.mem.close_f, phases = $('#phases');
    phases.style.setProperty('--pa', `${cf}fr`); phases.style.setProperty('--pc', `${nF - cf}fr`);
    phases.innerHTML = `<span class="ph a">reach and grasp</span><span class="ph c">carry and release</span><i class="head"></i>`;
    phases.style.gridTemplateColumns = `${cf}fr ${nF - cf}fr`;
    const line = $('#memLine'), ref = $('#memRef'), ring = $('#memGrip'), chip = $('#memChip'), head = $('.phases .head');
    memVid.loop = true;
    function live() {
      raf = on && step === 0 ? requestAnimationFrame(live) : 0;
      const f = Math.min(nF - 1, Math.floor(memVid.currentTime * fps + 1e-3)), T = track[f];
      const carry = f >= cf && Number.isFinite(T[5]);
      const [rx, ry] = P(carry ? [T[5], T[6]] : [T[0], T[1]]), [gx, gy] = P([T[2], T[3]]);
      line.setAttribute('x1', rx); line.setAttribute('y1', ry); line.setAttribute('x2', gx); line.setAttribute('y2', gy);
      ref.setAttribute('cx', rx); ref.setAttribute('cy', ry); ring.setAttribute('cx', gx); ring.setAttribute('cy', gy);
      chip.textContent = carry ? 'gripper relative to the plate' : 'gripper relative to the object';
      head.style.setProperty('--x', `${(f / (nF - 1) * 100).toFixed(1)}%`);
    }
    guideVid.addEventListener('timeupdate', () => { if (guideVid.currentTime * fps >= 8) tOv.classList.add('gone'); });
    guideVid.addEventListener('ended', () => ok.classList.add('show'));
    function go(s) {
      step = s; stage.dataset.step = String(s); clear();
      tabs.forEach((b, k) => { b.classList.toggle('on', k === s); b.setAttribute('aria-selected', String(k === s)); b.style.setProperty('--dur', `${DUR[k]}ms`); });
      const bar = tabs[s].querySelector('i'); bar.style.animation = 'none'; void bar.offsetWidth; bar.style.animation = '';
      if (s === 0) { memVid.currentTime = 0; play(memVid); if (!raf) raf = requestAnimationFrame(live); } else memVid.pause();
      const s1 = $('.s1');
      s1.classList.remove('go', 'pick'); qOv.classList.remove('drawn');
      if (s === 1) { later(60, () => qOv.classList.add('drawn')); later(700, () => s1.classList.add('go')); later(2900, () => s1.classList.add('pick')); }
      eOv.classList.remove('drawn'); tOv.classList.remove('drawn', 'gone'); ok.classList.remove('show'); guideVid.pause();
      try { guideVid.currentTime = 0; } catch (err) { /* not loaded yet */ }
      if (s === 2) { later(60, () => eOv.classList.add('drawn')); later(1100, () => tOv.classList.add('drawn')); later(2600, () => play(guideVid)); }
      if (on && !RM) later(DUR[s], () => go((s + 1) % 3));
      if (RM && s === 1) s1.classList.add('go', 'pick');
    }
    tabs.forEach((b, k) => b.addEventListener('click', () => go(k)));
    hook('method', { on() { on = true; guideVid.preload = 'auto'; go(0); }, off() { on = false; clear(); memVid.pause(); guideVid.pause(); },
      key(d) { go((step + d + 3) % 3); } });
  });

  /* ── 6b what RAAG adds: the memory fills up, a new success lands now and then ──
     A tile that has landed is drawn once, onto a layer of its own; a frame copies that layer and draws only the few
     tiles still landing and the pulse (redrawing all 750 tiles every frame made phones stutter). */
  safe('memory', () => {
    const W = D.wall, cv = $('#growCanvas');
    if (!W || !cv) return;
    const ctx = cv.getContext('2d'), n = W.n, r = rng(5), cap = LITE ? 1.5 : 2;
    const tileOf = shuffle([...Array(n).keys()], r), at = new Float32Array(n);
    for (let s = 0; s < n; s++) at[s] = Math.min(1, s / n * .82 + r() * .18);
    const num = $('#growN'), FILL = 4.6, tick = {};
    const layer = document.createElement('canvas'), lctx = layer.getContext('2d'), landed = new Uint8Array(n);
    let on = false, raf = 0, t0 = 0, size = '', shown = -1, cols = 1, cw = 1, ch = 1, pulse = { slot: -1, t: 0 }, nextPulse = FILL + .6;
    const growRO = new ResizeObserver(() => fit(cv, cap));
    growRO.observe(cv);
    const kOf = (s, t) => (t - (.3 + at[s] * FILL)) / .45;
    const tile = (c, s, a, sc) => { const x = (s % cols) * cw, y = Math.floor(s / cols) * ch, idx = tileOf[s];
      c.globalAlpha = a;
      c.drawImage(sprite, (idx % W.cols) * W.tw, Math.floor(idx / W.cols) * W.th, W.tw, W.th,
        x + cw * (1 - sc) / 2 + .5, y + ch * (1 - sc) / 2 + .5, cw * sc - 1, ch * sc - 1);
      return [x, y]; };
    function reset() {   // the empty memory, at the canvas's current size
      const w = cv._w, h = cv._h;
      cols = Math.max(1, Math.round(Math.sqrt(n * (w / h) * .75))); cw = w / cols; ch = h / Math.ceil(n / cols);
      layer.width = cv.width; layer.height = cv.height; size = `${cv.width}x${cv.height}`; landed.fill(0);
      lctx.setTransform(cv._dpr, 0, 0, cv._dpr, 0, 0); lctx.globalAlpha = 1; lctx.fillStyle = '#0c0f14'; lctx.fillRect(0, 0, w, h);
      lctx.globalAlpha = .5; lctx.strokeStyle = 'rgba(255,255,255,.06)'; lctx.lineWidth = 1;
      for (let s = 0; s < n; s++) lctx.strokeRect((s % cols) * cw + 1, Math.floor(s / cols) * ch + 1, cw - 2, ch - 2);
    }
    function draw(now) {
      raf = on ? requestAnimationFrame(draw) : 0;
      if (!sprite.complete || !sprite.naturalWidth || !cv._w || !due(tick, now)) return;
      if (!t0) { t0 = now; size = ''; }
      if (size !== `${cv.width}x${cv.height}`) reset();
      const t = RM ? 99 : (now - t0) / 1000, landing = [];
      if (t > nextPulse) { pulse = { slot: Math.floor(r() * n), t }; nextPulse = t + 1.4 + r() * .8; }
      let count = 0;
      for (let s = 0; s < n; s++) {
        const k = kOf(s, t);
        if (k <= 0) continue;
        count++;
        if (k < 1) landing.push(s);
        else if (!landed[s]) { landed[s] = 1; tile(lctx, s, 1, 1); }
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1; ctx.drawImage(layer, 0, 0);
      ctx.setTransform(cv._dpr, 0, 0, cv._dpr, 0, 0);
      landing.forEach(s => { const k = kOf(s, t), e = ease(k), [x, y] = tile(ctx, s, e, .55 + .45 * e);
        ctx.globalAlpha = (1 - k) * .55; ctx.fillStyle = '#3ddc97'; ctx.fillRect(x, y, cw, ch); });
      const ps = pulse.slot;
      if (ps >= 0 && kOf(ps, t) > 0 && t - pulse.t < 1.6) {
        const q = (t - pulse.t) / 1.6, x = (ps % cols) * cw, y = Math.floor(ps / cols) * ch;
        ctx.globalAlpha = 1 - q; ctx.strokeStyle = '#3ddc97'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(x + cw / 2, y + ch / 2, 3 + q * 16, 0, 7); ctx.stroke();
      }
      if (count !== shown) { shown = count; num.textContent = count; }
    }
    hook('why', { on() { on = true; t0 = 0; pulse = { slot: -1, t: 0 }; nextPulse = FILL + .6; if (!raf) raf = requestAnimationFrame(draw); }, off() { on = false; } });
    sprite.addEventListener('load', () => { if (on && !raf) raf = requestAnimationFrame(draw); });
  });

  /* ── 6c what RAAG adds: the same nudge on three kinds of action output, one after the other ── */
  safe('heads', () => {
    const cv = $('#headCv');
    if (!cv) return;
    let on = false, raf = 0, t0 = 0;
    const tick = {}, small = (w, h) => w < 240 || h < 120, font = sm => `${sm ? 10 : 12}px Inter, system-ui, sans-serif`;
    const headRO = new ResizeObserver(() => fit(cv));
    headRO.observe(cv);
    const k = t => { const c = t % 6.4; return c < 1.3 ? 0 : c < 2.6 ? ease((c - 1.3) / 1.3) : c < 5.1 ? 1 : 1 - ease((c - 5.1) / 1.3); };
    const ink = '#eef1f6', dim = '#707a89', blue = '#4aa8ff', orange = '#ffaa2b';
    const txt = (ctx, s, x, y, col = dim, al = 'left') => { ctx.fillStyle = col; ctx.textAlign = al; ctx.fillText(s, x, y); };
    const softmax = L => { const m = Math.max(...L), e = L.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); };
    const N = 23, xs = [...Array(N)].map((_, i) => -1 + 2 * i / (N - 1)), mu = -.4, u = .46;
    const L0 = xs.map((x, i) => -((x - mu) ** 2) / .11 + .28 * Math.sin(i * 1.9)), bias = xs.map(x => -8 * (x - u) ** 2);
    const pA = softmax(L0), pB = softmax(L0.map((l, i) => l + bias[i])), pMax = Math.max(...pA, ...pB);
    const rr = rng(3), M = 26, y0 = [...Array(M)].map(() => (rr() * 2 - 1) * .95), zz = [...Array(M)].map(() => rr() * 2 - 1);
    const DRAW = {
      tokens(ctx, w, h, g) {
        const sm = small(w, h), pad = sm ? 10 : 18, top = sm ? 24 : 46, base = h - (sm ? 22 : 38), bw = (w - 2 * pad) / N, p = softmax(L0.map((l, i) => l + g * bias[i]));
        const X = x => pad + (x + 1) / 2 * (w - 2 * pad);
        let am = 0; p.forEach((v, i) => { if (v > p[am]) am = i; });
        ctx.globalAlpha = .12 + .55 * g; ctx.strokeStyle = blue; ctx.lineWidth = 1.5; ctx.setLineDash([5, 5]); ctx.beginPath();
        xs.forEach((x, i) => { const y = top + (base - top) * (1 - Math.exp(bias[i] / 4)); i ? ctx.lineTo(X(x), y) : ctx.moveTo(X(x), y); }); ctx.stroke(); ctx.setLineDash([]);
        p.forEach((v, i) => { const hh = v / pMax * (base - top), near = Math.exp(-((xs[i] - u) ** 2) / .05) * g;
          ctx.globalAlpha = 1; ctx.fillStyle = near > .3 ? blue : i === am ? ink : '#5c6676'; ctx.globalAlpha = .45 + .55 * Math.max(near, i === am ? 1 : 0);
          ctx.fillRect(pad + i * bw + 1.5, base - hh, bw - 3, hh); });
        const m0 = sm ? 3 : 6, m1 = sm ? 9 : 15, ly = base + (sm ? 19 : 30);
        ctx.globalAlpha = 1; ctx.fillStyle = blue; ctx.beginPath(); ctx.moveTo(X(u), base + m0); ctx.lineTo(X(u) - 6, base + m1); ctx.lineTo(X(u) + 6, base + m1); ctx.fill();
        ctx.strokeStyle = 'rgba(255,255,255,.15)'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad, base + .5); ctx.lineTo(w - pad, base + .5); ctx.stroke();
        ctx.font = font(sm);
        txt(ctx, 'target', X(u), ly, blue, 'center'); txt(ctx, 'tokens', pad, ly);
        txt(ctx, g > .5 ? (sm ? 'nudged by RAAG' : 'action tokens, nudged by RAAG') : 'action tokens', pad, sm ? 13 : 18, g > .5 ? blue : dim);
        txt(ctx, 'chosen', pad + am * bw + bw / 2, base - p[am] / pMax * (base - top) - 8, ink, 'center');
      },
      flow(ctx, w, h, g, t) {
        const sm = small(w, h), pad = sm ? 10 : 20, X = s => pad + s * (w - 2 * pad), Y = v => h / 2 - v * h * .36, m = -.42, uu = .5, S = 36;
        ctx.globalAlpha = .14; ctx.fillStyle = '#9aa5b5'; ctx.fillRect(X(.9), Y(m + .17), w - pad - X(.9), Y(m - .17) - Y(m + .17));
        ctx.globalAlpha = .08 + .2 * g; ctx.fillStyle = blue; ctx.fillRect(X(.9), Y(uu + .15), w - pad - X(.9), Y(uu - .15) - Y(uu + .15));
        const path = (j, s) => { const e = ease(s), a = m + .14 * zz[j], b = uu + .1 * zz[j]; return y0[j] * (1 - e) + (a + g * s * s * (b - a)) * e; };
        for (let j = 0; j < M; j++) {
          ctx.globalAlpha = .22 + .2 * g; ctx.strokeStyle = g > .5 ? blue : '#8b96a6'; ctx.lineWidth = 1.2; ctx.beginPath();
          for (let q = 0; q <= S; q++) { const s = q / S, y = Y(path(j, s)); q ? ctx.lineTo(X(s), y) : ctx.moveTo(X(s), y); } ctx.stroke();
          const s = (t * .32 + j / M) % 1; ctx.globalAlpha = .95; ctx.fillStyle = s > .85 ? (g > .5 ? blue : ink) : ink;
          ctx.beginPath(); ctx.arc(X(s), Y(path(j, s)), 2.2, 0, 7); ctx.fill();
        }
        ctx.globalAlpha = 1; ctx.font = font(sm);
        txt(ctx, 'noise', pad, h - (sm ? 5 : 12)); txt(ctx, 'action', w - pad, h - (sm ? 5 : 12), dim, 'right');
        txt(ctx, 'target', w - pad - 4, Y(uu + .15) - 6, blue, 'right'); txt(ctx, "model's own", w - pad - 4, Y(m - .17) + (sm ? 12 : 15), dim, 'right');
        txt(ctx, g > .5 ? (sm ? 'nudged by RAAG' : 'flow samples, nudged by RAAG') : 'flow samples', pad, sm ? 13 : 18, g > .5 ? blue : dim);
      },
      chunk(ctx, w, h, g) {
        const sm = small(w, h), S = [w * .1, h * .8], Pp = [w * .9, h * .72], O = [w * .66, h * .44], T = [w * .66, h * .24];
        const bez = (a, c, b, s) => [(1 - s) ** 2 * a[0] + 2 * (1 - s) * s * c[0] + s * s * b[0], (1 - s) ** 2 * a[1] + 2 * (1 - s) * s * c[1] + s * s * b[1]];
        const K = 8, pol = [], tar = [], mix = [];
        for (let i = 1; i <= K; i++) { const s = i / K; pol.push(bez(S, [w * .45, h * .55], Pp, s)); tar.push(bez(S, [w * .3, h * .3], T, s)); }
        pol.forEach((p, i) => { const q = tar[i], a = .62 * g; mix.push([p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a]); });
        const poly = (pts, col, dash, lw, al) => { ctx.globalAlpha = al; ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(S[0], S[1]); pts.forEach(p => ctx.lineTo(p[0], p[1])); ctx.stroke(); ctx.setLineDash([]); };
        poly(pol, '#8b96a6', [4, 5], 1.6, .8); poly(tar, blue, [3, 5], 1.4, .25 + .45 * g); poly(mix, ink, [], 2.4, 1);
        ctx.globalAlpha = 1; mix.forEach(p => { ctx.fillStyle = ink; ctx.beginPath(); ctx.arc(p[0], p[1], 3, 0, 7); ctx.fill(); });
        ctx.fillStyle = '#5c6676'; ctx.beginPath(); ctx.arc(S[0], S[1], 5, 0, 7); ctx.fill();
        ctx.strokeStyle = blue; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.arc(T[0], T[1], 9, 0, 7); ctx.stroke();
        ctx.setLineDash([3, 3]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(O[0], O[1] - 7); ctx.lineTo(T[0], T[1] + 10); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = orange; ctx.beginPath(); ctx.arc(O[0], O[1], 6, 0, 7); ctx.fill();
        ctx.font = font(sm);
        txt(ctx, 'target', T[0] + 14, T[1] + 4, blue); txt(ctx, 'object', O[0], O[1] + (sm ? 19 : 24), orange, 'center');
        txt(ctx, "model's own", Pp[0] - 4, Pp[1] + (sm ? 15 : 20), dim, 'right'); txt(ctx, 'gripper', S[0] - 2, S[1] + (sm ? 15 : 20), dim);
        txt(ctx, g > .5 ? (sm ? 'nudged by RAAG' : 'predicted actions, nudged by RAAG') : 'predicted actions', sm ? 10 : 18, sm ? 13 : 18, g > .5 ? blue : dim);
      },
    };
    const KINDS = ['tokens', 'flow', 'chunk'], CYC = 6.4;
    function frame(now) {
      raf = on && !RM ? requestAnimationFrame(frame) : 0;
      if (!cv._w || !due(tick, now)) return;
      if (!t0) t0 = now;
      const t = (now - t0) / 1000, g = RM ? 1 : k(t), c = t % CYC, kind = KINDS[Math.floor(t / CYC) % 3];
      const ctx = cv.getContext('2d'); ctx.setTransform(cv._dpr, 0, 0, cv._dpr, 0, 0); ctx.globalAlpha = 1;
      ctx.clearRect(0, 0, cv._w, cv._h); DRAW[kind](ctx, cv._w, cv._h, g, t);
      const fade = RM ? 1 : Math.min(1, c / .3, (CYC - c) / .3);
      if (fade < 1) { ctx.globalAlpha = 1 - fade; ctx.fillStyle = '#0c0f14'; ctx.fillRect(0, 0, cv._w, cv._h); }
    }
    hook('why', { on() { on = true; t0 = 0; if (!raf) raf = requestAnimationFrame(frame); }, off() { on = false; } });
  });

  /* ── 7 results: the README's table as dumbbells ── */
  safe('results', () => {
    const BIG = [[24.0, 68.6, 'Unseen scenes · simulation'], [1.0, 40.6, 'Real-to-sim'], [10.0, 56.7, 'Real robot · unseen plate']];
    const RES = [
      ['LIBERO-Plus', [['π0', 46.3, 63.3], ['π0.5', 85.7, 89.2], ['OpenVLA-OFT', 69.6, 80.9]]],
      ['SimplerEnv', [['OpenVLA-7B', 1.0, 40.6], ['SpatialVLA', 42.7, 62.5]]],
      ['FailureBench', [['OpenVLA-OFT', 13.1, 58.3], ['OpenVLA-OFT-GRPO', 48.2, 62.6], ['OpenVLA-OFT-PPO', 66.0, 70.7]]],
      ['ManiSkill3', [['OpenVLA-OFT', 24.0, 68.6], ['OpenVLA-OFT-GRPO', 57.5, 72.0], ['OpenVLA-OFT-PPO', 75.9, 82.3]]],
      ['Real robot', [['Black plate, as in training', 33.3, 61.7], ['White plate, unseen', 10.0, 56.7]]],
    ];
    $('#big').innerHTML = BIG.map(([a, b, s]) => `<div class="stat"><div class="n"><s>${a.toFixed(1)}</s><i>→</i><b data-to="${b}">${b.toFixed(1)}</b><small>%</small></div><p>${esc(s)}</p></div>`).join('');
    let k = 0;
    $('#resCards').innerHTML = RES.map(([b, rows], i) => `<div class="card${i === 4 ? ' robot' : ''}" data-a style="--i:${2 + i}"><h3>${esc(b)}</h3>` +
      rows.map(([p, a, v]) => `<div class="db" style="--a:${a};--b:${v};--k:${k++}"><span class="nm">${esc(p)}</span><span class="trk"><i class="seg"></i><i class="pt pa"></i><i class="pt pb"></i>` +
        `<b class="va">${a.toFixed(1)}</b><b class="vb">${v.toFixed(1)}</b></span></div>`).join('') + '</div>').join('');
    hook('results', { on() {
      if (RM) return;
      $$('#big b[data-to]').forEach(el => { const to = +el.dataset.to, from = +el.parentElement.querySelector('s').textContent, t0 = performance.now();
        const tick = now => { const x = Math.min(1, (now - t0) / 1300); el.textContent = (from + (to - from) * ease(x)).toFixed(1); if (x < 1) requestAnimationFrame(tick); };
        requestAnimationFrame(tick); });
    }, off() {} });
  });

  /* ── 8 examples: frozen | RAAG | recalled memory, each clip holding its last frame until all three end ── */
  safe('examples', () => {
    const list = ['position', 'texture', 'distractor', 'failurebench', 'simpler', 'camera', 'robot'].map(k => EX[k]).filter(Boolean);
    const track = $('#xTrack'), chips = $('#xChips');
    const fig = (cls, e, f, title, text) => `<figure class="${cls}"><div class="vbox" style="--poster:url('assets/ex/${e.key}/${f}.jpg')"><video src="assets/ex/${e.key}/${f}.mp4" poster="assets/ex/${e.key}/${f}.jpg" muted playsinline preload="none"></video>` +
      (cls === 'mm' ? '' : `<span class="end">${cls === 'fz' ? '✕ failed' : '✓ success'}</span>`) + `</div><figcaption><b>${esc(title)}</b>${esc(text)}</figcaption></figure>`;
    track.innerHTML = list.map((e, i) => `<div class="slide${e.bench === 'LIBERO-Plus' ? ' sq' : ''}" data-i="${i}" role="group" aria-label="${esc(e.change)}">` +
      fig('fz', e, 'frozen', 'Model alone', e.frozen) + fig('rg', e, 'raag', 'With RAAG', e.raag) + fig('mm', e, 'memory', 'Recalled memory', e.recalled) + '</div>').join('');
    chips.innerHTML = list.map((e, i) => `<button type="button" role="tab" data-i="${i}">${esc(e.change)}</button>`).join('');
    const slides = $$('.slide', track), cbtn = $$('button', chips);
    let cur = 0, on = false;
    const sets = slides.map(s => clipSet($$('figure', s)));
    const start = i => sets[i].start();
    function stopAll() { sets.forEach(x => x.stop()); }
    function show(i) {
      cur = i; cbtn.forEach((b, j) => { b.classList.toggle('on', j === i); b.setAttribute('aria-selected', String(j === i)); });
      // keep the chosen chip in view by scrolling the chip row only (scrollIntoView would move the whole page too)
      const c = cbtn[i];
      if (c && chips.scrollWidth > chips.clientWidth) {
        const x = c.getBoundingClientRect().left - chips.getBoundingClientRect().left + chips.scrollLeft;
        chips.scrollTo({ left: x - (chips.clientWidth - c.offsetWidth) / 2, behavior: RM ? 'auto' : 'smooth' });
      }
      stopAll(); if (on) start(i);
    }
    const goTo = i => { i = (i + slides.length) % slides.length; track.scrollTo({ left: slides[i].offsetLeft - slides[0].offsetLeft, behavior: RM ? 'auto' : 'smooth' }); if (i !== cur) show(i); };
    const slideIO = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && e.intersectionRatio > .6) { const i = +e.target.dataset.i; if (i !== cur) show(i); } }), { root: track, threshold: [.6] });
    slides.forEach(s => slideIO.observe(s));
    cbtn.forEach(b => b.addEventListener('click', () => goTo(+b.dataset.i)));
    $('#xPrev').addEventListener('click', () => goTo(cur - 1));
    $('#xNext').addEventListener('click', () => goTo(cur + 1));
    hook('examples', { on() { on = true; show(cur); }, off() { on = false; stopAll(); }, key(d) { goTo(cur + d); } });
  });

  /* ── 9 copy buttons ── */
  safe('copy', () => {
    $$('.copy').forEach(b => b.addEventListener('click', async () => {
      const el = document.getElementById(b.dataset.copy);
      try { await navigator.clipboard.writeText(el.innerText); b.textContent = 'Copied'; } catch (err) { b.textContent = 'Select the text to copy'; }
      setTimeout(() => { b.textContent = 'Copy'; }, 1800);
    }));
  });

  /* ── fit: each page is one screen; content that would not fit is zoomed out a little ── */
  safe('fit', () => {
    const wraps = $$('.page > .wrap');
    let raf = 0;
    function fitAll() {
      raf = 0;
      wraps.forEach(w => { w.style.zoom = ''; w.style.width = ''; });
      if (RM) return;
      const narrow = innerWidth <= 900, least = innerWidth <= 600 ? .66 : .7;
      wraps.forEach(w => {
        const p = w.parentElement, cs = getComputedStyle(p), r = w.getBoundingClientRect();
        const avail = innerHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
        if (r.height <= avail + 1) return;
        // on narrow screens pictures take the full width, and zoom alone would not shrink them: the width is held
        // too, so the whole page scales alike
        if (narrow) w.style.width = `${r.width}px`;
        w.style.zoom = Math.max(least, (avail - 2) / r.height).toFixed(3);
      });
    }
    const later = () => { if (!raf) raf = requestAnimationFrame(fitAll); };
    fitAll();
    addEventListener('resize', later);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(later);
    addEventListener('load', later);
  });

  /* ── the deck: one current page; dots, progress, keys ── */
  safe('deck', () => {
    const pages = $$('.page'), top = $('.top'), prog = $('.progress');
    $('#dots').innerHTML = pages.map(p => `<a href="#${p.id}" aria-label="${esc(p.dataset.label)}"><span>${esc(p.dataset.label)}</span></a>`).join('');
    const dots = $$('#dots a'), story = $('#story');
    story.innerHTML = pages.filter(p => p.id !== 'top').map((p, i) => `${i ? '<i aria-hidden="true">›</i>' : ''}<a href="#${p.id}">${esc(p.dataset.label)}</a>`).join('');
    const marks = $$('a', story);
    let current = null;
    function activate(p) {
      if (current === p) return;
      if (current) { current.classList.remove('on'); (hooks[current.id] || []).forEach(h => safe('off ' + current.id, () => h.off())); }
      current = p; p.classList.add('on');
      (hooks[p.id] || []).forEach(h => safe('on ' + p.id, () => h.on()));
      dots.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + p.id));
      const k = marks.findIndex(a => a.getAttribute('href') === '#' + p.id);
      marks.forEach((a, j) => { a.classList.toggle('on', j === k); a.classList.toggle('past', k >= 0 && j < k); if (j === k) a.setAttribute('aria-current', 'step'); else a.removeAttribute('aria-current'); });
      top.classList.toggle('solid', p.id !== 'top');
      try { history.replaceState(null, '', p.id === 'top' ? location.pathname + location.search : '#' + p.id); } catch (err) { /* sandboxed */ }
    }
    /* The current page is the one under the middle of the window, read from the scroll position. (An
       IntersectionObserver's rootMargin cannot do this: browsers ignore it inside a cross-origin frame, such as an
       embedded preview, where the next page, touching the bottom edge, would take over from the page on screen.) */
    let rafS = 0;
    function sync() {
      rafS = 0;
      const h = document.documentElement, mid = innerHeight / 2;
      prog.style.setProperty('--p', (h.scrollTop / Math.max(1, h.scrollHeight - innerHeight)).toFixed(4));
      const p = pages.find(q => { const r = q.getBoundingClientRect(); return r.top <= mid && r.bottom > mid; });
      if (p) activate(p);
    }
    const later = () => { if (!rafS) rafS = requestAnimationFrame(sync); };
    addEventListener('scroll', later, { passive: true });
    addEventListener('resize', later);
    sync();

    /* One gesture, one page. On wide screens the wheel, a trackpad swipe and the paging keys move exactly one page:
       the browser's own snapping can skip pages on a fast swipe. On touch screens one swipe turns one page. */
    const root = document.documentElement;
    const wide = () => innerWidth > 900 && !RM;
    const swiping = () => root.classList.contains('swipe');
    const at = () => { const y = scrollY + innerHeight / 2; let k = 0; pages.forEach((p, i) => { if (p.offsetTop <= y) k = i; }); return k; };
    let moving = false, lastT = 0, gest = { dir: 0, acc: 0, fired: false };
    function glide(y) {
      y = Math.max(0, Math.min(root.scrollHeight - innerHeight, Math.round(y)));
      if (Math.abs(scrollY - y) < 2) return;
      moving = true;
      scrollTo({ top: y, behavior: RM ? 'auto' : 'smooth' });
      const t0 = performance.now();
      const wait = () => { if (Math.abs(scrollY - y) < 2 || performance.now() - t0 > 1400) moving = false; else requestAnimationFrame(wait); };
      requestAnimationFrame(wait);
    }
    const goPage = i => glide(pages[Math.max(0, Math.min(pages.length - 1, i))].offsetTop);
    // a page taller than the window (a very short window) scrolls within itself before turning
    const inside = dir => { const p = pages[at()], y0 = p.offsetTop, y1 = y0 + p.offsetHeight;
      return dir > 0 ? scrollY + innerHeight < y1 - 2 : scrollY > y0 + 2; };
    function step(dir) {
      if (moving) return;
      const i = at(), y0 = pages[i].offsetTop, y1 = y0 + pages[i].offsetHeight;
      if (dir > 0 && scrollY + innerHeight < y1 - 2) glide(Math.min(y1 - innerHeight, scrollY + innerHeight * .8));
      else if (dir < 0 && scrollY > y0 + 2) glide(Math.max(y0, scrollY - innerHeight * .8));
      else goPage(i + dir);
    }
    addEventListener('wheel', e => {
      if (!wide() || e.ctrlKey || !e.deltaY || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
      // when the event was made, not when it was handled: a busy page delays events, and must not split a swipe in two
      const now = e.timeStamp || performance.now(), dir = Math.sign(e.deltaY);
      if (now - lastT > 220 || dir !== gest.dir) gest = { dir, acc: 0, fired: false };   // a new gesture
      lastT = now;
      if (!moving && inside(dir)) return;
      e.preventDefault();
      if (moving || gest.fired) return;                                                   // the rest of a gesture, or its inertia
      gest.acc += e.deltaY;
      if (Math.abs(gest.acc) < 24) return;
      gest.fired = true;
      goPage(at() + dir);
    }, { passive: false });
    $$('#dots a, #story a, .cue').forEach(a => a.addEventListener('click', e => {
      const i = pages.findIndex(p => '#' + p.id === a.getAttribute('href'));
      if (i >= 0 && (wide() || swiping())) { e.preventDefault(); goPage(i); }
    }));

    /* Touch screens: a swipe up or down turns one page (or moves within a page taller than the screen). The browser's
       own vertical panning is off there (style.css: html.swipe), so a hard flick cannot fly past pages; sideways rows
       (the example videos, their chips) still scroll by themselves. Pinch-zoomed in, native panning comes back. */
    if (!RM && matchMedia('(pointer: coarse)').matches) {
      root.classList.add('swipe');
      const vv = window.visualViewport;
      if (vv) vv.addEventListener('resize', () => root.classList.toggle('swipe', vv.scale < 1.02));
      let g = null;
      const fire = dir => { g.fired = true; step(dir); };
      addEventListener('touchstart', e => {
        const t = e.touches[0];
        g = e.touches.length === 1 && swiping() ? { x: t.clientX, y: t.clientY, t: e.timeStamp, axis: '', fired: false } : null;
      }, { passive: true });
      // browsers that cannot switch vertical panning off in CSS are stopped here instead
      const css = window.CSS && CSS.supports && CSS.supports('touch-action', 'pan-x pinch-zoom');
      addEventListener('touchmove', e => {
        if (!g) return;
        if (e.touches.length !== 1) { g = null; return; }
        const dx = e.touches[0].clientX - g.x, dy = e.touches[0].clientY - g.y;
        if (!g.axis && Math.hypot(dx, dy) > 8) g.axis = Math.abs(dy) > Math.abs(dx) ? 'y' : 'x';
        if (g.axis !== 'y') return;
        if (!css && e.cancelable) e.preventDefault();
        if (!g.fired && Math.abs(dy) > 44) fire(dy < 0 ? 1 : -1);
      }, { passive: css });
      addEventListener('touchend', e => {
        if (!g) return;
        const t = e.changedTouches[0], dx = t.clientX - g.x, dy = t.clientY - g.y;
        // a short, quick flick turns the page too
        if (!g.fired && Math.abs(dy) > 18 && Math.abs(dy) > 1.2 * Math.abs(dx) && e.timeStamp - g.t < 320) fire(dy < 0 ? 1 : -1);
        g = null;
      }, { passive: true });
      addEventListener('touchcancel', () => { g = null; }, { passive: true });
      // after a turn of the phone, back to the top of the page on screen
      let rt = 0;
      const align = () => { if (swiping() && !moving) { const y = pages[at()].offsetTop; if (Math.abs(scrollY - y) > 1) scrollTo({ top: y }); } };
      addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(align, 250); });
      addEventListener('load', align);
    }

    const STEP = { PageDown: 1, PageUp: -1, ArrowDown: 1, ArrowUp: -1, ' ': 1 };
    addEventListener('keydown', e => {
      if (!current || e.altKey || e.ctrlKey || e.metaKey || /input|textarea|select/i.test(e.target.tagName)) return;
      const h = (hooks[current.id] || []).find(x => x.key);
      if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && h) { e.preventDefault(); h.key(e.key === 'ArrowRight' ? 1 : -1); return; }
      if (!wide() || (e.key === ' ' && e.target.closest('button, a'))) return;
      let to = null;
      if (e.key in STEP) { const dir = e.key === ' ' && e.shiftKey ? -1 : STEP[e.key]; if (inside(dir)) return; to = at() + dir; }
      else if (e.key === 'Home') to = 0;
      else if (e.key === 'End') to = pages.length - 1;
      if (to === null) return;
      e.preventDefault(); if (!moving) goPage(to);
    });
  });
}
