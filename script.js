'use strict';

/* ═══════════════════════════════════════════════════════════════════════════
   1. NAV — scroll shadow
═══════════════════════════════════════════════════════════════════════════ */
(function navScroll() {
  const nav = document.getElementById('nav');
  if (!nav) return;
  const tick = () => nav.classList.toggle('scrolled', window.scrollY > 48);
  window.addEventListener('scroll', tick, { passive: true });
  tick();
}());

/* ═══════════════════════════════════════════════════════════════════════════
   2. NAV — mobile hamburger
═══════════════════════════════════════════════════════════════════════════ */
(function navMobile() {
  const btn   = document.getElementById('nav-hamburger');
  const links = document.getElementById('nav-links');
  if (!btn || !links) return;

  btn.addEventListener('click', () => {
    const open = links.classList.toggle('open');
    btn.classList.toggle('open', open);
    btn.setAttribute('aria-expanded', String(open));
  });

  links.querySelectorAll('a').forEach(a =>
    a.addEventListener('click', () => {
      links.classList.remove('open');
      btn.classList.remove('open');
      btn.setAttribute('aria-expanded', 'false');
    })
  );
}());

/* ═══════════════════════════════════════════════════════════════════════════
   3. ACCORDION — detail-toggle buttons
   Each button carries:
     data-target  = panel element ID
     data-open    = label when panel IS open  (shown so user can close)
     data-close   = label when panel IS closed (shown so user can open)
═══════════════════════════════════════════════════════════════════════════ */
(function accordions() {
  document.querySelectorAll('.detail-toggle').forEach(btn => {
    btn.addEventListener('click', () => {
      const panel  = document.getElementById(btn.dataset.target);
      if (!panel) return;
      const isOpen = panel.classList.toggle('open');
      btn.textContent = isOpen ? btn.dataset.open : btn.dataset.close;
      btn.setAttribute('aria-expanded', String(isOpen));
    });
  });
}());

/* ═══════════════════════════════════════════════════════════════════════════
   4. SCROLL-REVEAL — open an accordion panel then scroll to an anchor inside
   Each button carries:
     data-open-panel = panel element ID to open
     data-scroll-to  = element ID to scroll to after panel opens
═══════════════════════════════════════════════════════════════════════════ */
(function scrollReveal() {
  document.querySelectorAll('.scroll-reveal').forEach(btn => {
    btn.addEventListener('click', () => {
      const panelId  = btn.dataset.openPanel;
      const anchorId = btn.dataset.scrollTo;
      const panel    = document.getElementById(panelId);
      const toggle   = document.querySelector(`.detail-toggle[data-target="${panelId}"]`);

      if (panel && !panel.classList.contains('open')) {
        panel.classList.add('open');
        if (toggle) {
          toggle.textContent = toggle.dataset.open;
          toggle.setAttribute('aria-expanded', 'true');
        }
      }

      /* Give CSS grid-template-rows transition ~80ms head start */
      setTimeout(() => {
        const anchor = document.getElementById(anchorId);
        if (anchor) anchor.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 80);
    });
  });
}());

/* ═══════════════════════════════════════════════════════════════════════════
   5. INTERSECTION OBSERVER — fade-in on scroll
═══════════════════════════════════════════════════════════════════════════ */
(function fadeIn() {
  const els = document.querySelectorAll('.fade-in');
  if (!('IntersectionObserver' in window)) {
    els.forEach(el => el.classList.add('visible'));
    return;
  }
  const io = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        e.target.classList.add('visible');
        io.unobserve(e.target);
      }
    });
  }, { threshold: 0.10 });
  els.forEach(el => io.observe(el));
}());

/* ═══════════════════════════════════════════════════════════════════════════
   6. ACTIVE NAV LINK — highlight the section in view
═══════════════════════════════════════════════════════════════════════════ */
(function activeNav() {
  const sections = document.querySelectorAll('section[id]');
  const navLinks = document.querySelectorAll('.nav-link');
  if (!sections.length || !navLinks.length) return;

  const io = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        const href = `#${e.target.id}`;
        navLinks.forEach(l =>
          l.classList.toggle('active', l.getAttribute('href') === href)
        );
      }
    });
  }, { rootMargin: '-35% 0px -60% 0px' });

  sections.forEach(s => io.observe(s));
}());

/* ═══════════════════════════════════════════════════════════════════════════
   7. GP VISUALIZATION — live Gaussian Process posterior canvas
   ─────────────────────────────────────────────────────────────────────────
   Implements a proper GP regression with:
     • RBF (squared-exponential) kernel
     • Cholesky-based posterior mean + uncertainty bands
     • Observations added sequentially, resets after N_MAX
     • Observation points animate in with a radial glow
═══════════════════════════════════════════════════════════════════════════ */
(function gpViz() {
  const canvas = document.getElementById('gp-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');

  /* ── Hyperparameters ────────────────────────────────────────────────── */
  const GP_AMP   = 1.00;   // kernel signal amplitude σ_f
  const GP_LS    = 0.90;   // RBF length-scale ℓ
  const GP_NOISE = 0.09;   // observation noise σ_n
  const N_TEST   = 150;    // test-grid resolution
  const N_MAX    = 9;      // observations per cycle before reset
  const T_INIT   = 900;    // ms before first observation
  const T_OBS    = 1700;   // ms between observations
  const T_PAUSE  = 2800;   // ms pause at end of cycle before reset
  const X_MIN    = -4.3;
  const X_MAX    =  4.3;
  const Y_MIN    = -2.5;
  const Y_MAX    =  2.5;

  /* ── True latent function (hidden; only used to sample noisy obs) ───── */
  const f = x =>
    0.70 * Math.sin(2.00 * x) +
    0.38 * Math.cos(3.05 * x + 0.42) -
    0.14 * x;

  /* ── x-positions where observations will appear, in reveal order ────── */
  const SCHED = [-3.2, 0.5, -1.6, 2.3, -2.5, 1.2, 3.1, -0.6, 1.9];

  /* ── Mutable state ─────────────────────────────────────────────────── */
  let Xtr  = [];           // training x values
  let Ytr  = [];           // training y values (noisy)
  let Xte  = [];           // test-grid x values
  let post = null;         // current posterior { mu, sigma }
  let animIdx   = -1;      // index of observation currently animating in
  let animA     = 1.0;     // animation progress 0 → 1
  let needsDraw = true;
  let rafId     = null;
  let obsTimer  = null;

  /* ════════════════════════════════════════════════════════════════════
     GP MATH
     Notation follows Rasmussen & Williams Ch. 2.
  ═══════════════════════════════════════════════════════════════════ */

  /** RBF kernel k(x1, x2) = σ_f² exp(−½ (x1−x2)² / ℓ²) */
  function rbf(x1, x2) {
    const d = (x1 - x2) / GP_LS;
    return GP_AMP * GP_AMP * Math.exp(-0.5 * d * d);
  }

  /** Cholesky decomposition: returns lower-triangular L such that K = L Lᵀ */
  function chol(K) {
    const n = K.length;
    const L = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let s = K[i][j];
        for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        L[i][j] = (i === j) ? Math.sqrt(Math.max(s, 1e-14)) : s / L[j][j];
      }
    }
    return L;
  }

  /** Forward substitution: solve L x = b */
  function fwdSub(L, b) {
    const n = b.length;
    const x = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = b[i];
      for (let j = 0; j < i; j++) s -= L[i][j] * x[j];
      x[i] = s / L[i][i];
    }
    return x;
  }

  /** Backward substitution: solve Lᵀ x = b */
  function bkwSub(L, b) {
    const n = b.length;
    const x = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) {
      let s = b[i];
      for (let j = i + 1; j < n; j++) s -= L[j][i] * x[j];
      x[i] = s / L[i][i];
    }
    return x;
  }

  /**
   * GP posterior at test points Xte given training data (Xtr, Ytr).
   * Returns { mu: Float64Array, sigma: Float64Array }.
   */
  function gpPosterior(Xtr_, Ytr_, Xte_) {
    const n = Xtr_.length;
    const m = Xte_.length;
    const mu    = new Float64Array(m);
    const sigma = new Float64Array(m);

    /* Prior: mean = 0, std = GP_AMP */
    if (n === 0) {
      sigma.fill(GP_AMP);
      return { mu, sigma };
    }

    /* K(X,X) + σ_n² I  (n×n) */
    const K = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) =>
        rbf(Xtr_[i], Xtr_[j]) + (i === j ? GP_NOISE * GP_NOISE + 1e-9 : 0)
      )
    );
    const L     = chol(K);
    const alpha = bkwSub(L, fwdSub(L, Ytr_));   // (K + σ_n²I)⁻¹ y

    for (let i = 0; i < m; i++) {
      /* k_★ = [k(x★, x₁), …, k(x★, xₙ)]  (n-vector) */
      const kStar = Xtr_.map(x => rbf(Xte_[i], x));

      /* Posterior mean: μ(x★) = k_★ᵀ α */
      mu[i] = kStar.reduce((s, k, j) => s + k * alpha[j], 0);

      /* Posterior variance: σ²(x★) = k(x★,x★) − ‖L⁻¹ k_★‖² */
      const v  = fwdSub(L, kStar);
      const v2 = v.reduce((s, vi) => s + vi * vi, 0);
      sigma[i] = Math.sqrt(Math.max(rbf(Xte_[i], Xte_[i]) - v2, 1e-10));
    }
    return { mu, sigma };
  }

  /* ════════════════════════════════════════════════════════════════════
     CANVAS HELPERS
  ═══════════════════════════════════════════════════════════════════ */
  let CW = 0, CH = 0;   // logical canvas dimensions (CSS pixels)

  function resizeCanvas() {
    const dpr  = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    CW = rect.width  || 380;
    CH = rect.height || 240;
    canvas.width  = CW * dpr;
    canvas.height = CH * dpr;
    ctx.scale(dpr, dpr);
  }

  const PAD = { l: 14, r: 14, t: 18, b: 14 };

  /** World coordinates → canvas pixel coordinates */
  function toCanvas(x, y) {
    const pw = CW - PAD.l - PAD.r;
    const ph = CH - PAD.t - PAD.b;
    return [
      PAD.l + ((x - X_MIN) / (X_MAX - X_MIN)) * pw,
      PAD.t + (1 - (y - Y_MIN) / (Y_MAX - Y_MIN)) * ph,
    ];
  }

  /* ════════════════════════════════════════════════════════════════════
     DRAWING
  ═══════════════════════════════════════════════════════════════════ */
  function draw() {
    if (!CW || !CH) return;
    ctx.clearRect(0, 0, CW, CH);

    /* ── Background ── */
    ctx.fillStyle = '#0c1124';
    ctx.fillRect(0, 0, CW, CH);

    /* ── Subtle grid ── */
    ctx.strokeStyle = 'rgba(129,140,248,0.055)';
    ctx.lineWidth   = 1;
    [-1.6, -0.8, 0.8, 1.6].forEach(yv => {
      const [, cy] = toCanvas(X_MIN, yv);
      ctx.beginPath(); ctx.moveTo(PAD.l, cy); ctx.lineTo(CW - PAD.r, cy); ctx.stroke();
    });
    [-3, -1.5, 1.5, 3].forEach(xv => {
      const [cx] = toCanvas(xv, 0);
      ctx.beginPath(); ctx.moveTo(cx, PAD.t); ctx.lineTo(cx, CH - PAD.b); ctx.stroke();
    });

    /* ── Zero line ── */
    const [, zy] = toCanvas(X_MIN, 0);
    ctx.strokeStyle = 'rgba(129,140,248,0.14)';
    ctx.lineWidth   = 1;
    ctx.beginPath(); ctx.moveTo(PAD.l, zy); ctx.lineTo(CW - PAD.r, zy); ctx.stroke();

    if (!post || !Xte.length) return;
    const { mu, sigma } = post;
    const m = Xte.length;

    /* ── 2σ uncertainty band ── */
    ctx.beginPath();
    for (let i = 0; i < m; i++) {
      const [cx, cy] = toCanvas(Xte[i], mu[i] + 2 * sigma[i]);
      i === 0 ? ctx.moveTo(cx, cy) : ctx.lineTo(cx, cy);
    }
    for (let i = m - 1; i >= 0; i--) {
      const [cx, cy] = toCanvas(Xte[i], mu[i] - 2 * sigma[i]);
      ctx.lineTo(cx, cy);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(129,140,248,0.07)';
    ctx.fill();

    /* ── 1σ uncertainty band ── */
    ctx.beginPath();
    for (let i = 0; i < m; i++) {
      const [cx, cy] = toCanvas(Xte[i], mu[i] + sigma[i]);
      i === 0 ? ctx.moveTo(cx, cy) : ctx.lineTo(cx, cy);
    }
    for (let i = m - 1; i >= 0; i--) {
      const [cx, cy] = toCanvas(Xte[i], mu[i] - sigma[i]);
      ctx.lineTo(cx, cy);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(129,140,248,0.17)';
    ctx.fill();

    /* ── Posterior mean line ── */
    ctx.beginPath();
    for (let i = 0; i < m; i++) {
      const [cx, cy] = toCanvas(Xte[i], mu[i]);
      i === 0 ? ctx.moveTo(cx, cy) : ctx.lineTo(cx, cy);
    }
    ctx.strokeStyle = '#818cf8';
    ctx.lineWidth   = 2;
    ctx.lineJoin    = 'round';
    ctx.lineCap     = 'round';
    ctx.stroke();

    /* ── Training observations ── */
    Xtr.forEach((x, i) => {
      const [cx, cy] = toCanvas(x, Ytr[i]);
      const a = (i === animIdx) ? animA : 1.0;
      const r = 4.5 + 2.5 * (1 - a);    // starts bigger, settles at r=4.5

      /* Radial glow */
      const grd = ctx.createRadialGradient(cx, cy, 0, cx, cy, r * 3);
      grd.addColorStop(0, `rgba(56,189,248,${0.30 * a})`);
      grd.addColorStop(1, 'rgba(56,189,248,0)');
      ctx.beginPath();
      ctx.arc(cx, cy, r * 3, 0, Math.PI * 2);
      ctx.fillStyle = grd;
      ctx.fill();

      /* Filled dot */
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle   = `rgba(56,189,248,${a})`;
      ctx.strokeStyle = `rgba(255,255,255,${0.55 * a})`;
      ctx.lineWidth   = 1;
      ctx.fill();
      ctx.stroke();
    });

    /* ── n= counter ── */
    ctx.font      = '9px "JetBrains Mono", monospace';
    ctx.fillStyle = 'rgba(129,140,248,0.40)';
    ctx.textAlign = 'right';
    ctx.fillText(`n = ${Xtr.length}`, CW - PAD.r - 4, PAD.t + 12);
  }

  /* ════════════════════════════════════════════════════════════════════
     ANIMATION LOOP
  ═══════════════════════════════════════════════════════════════════ */
  function loop() {
    rafId = requestAnimationFrame(loop);
    /* Tick new-observation fade-in */
    if (animIdx >= 0 && animA < 1) {
      animA    = Math.min(1, animA + 0.042);
      needsDraw = true;
      if (animA >= 1) animIdx = -1;
    }
    if (needsDraw) {
      draw();
      needsDraw = false;
    }
  }

  /* ════════════════════════════════════════════════════════════════════
     OBSERVATION SCHEDULER
  ═══════════════════════════════════════════════════════════════════ */
  function sched(delay) {
    clearTimeout(obsTimer);
    obsTimer = setTimeout(addObs, delay);
  }

  function addObs() {
    if (Xtr.length >= N_MAX) {
      /* Pause at N_MAX, then reset */
      obsTimer = setTimeout(reset, T_PAUSE);
      return;
    }
    const x  = SCHED[Xtr.length];
    const y  = f(x) + (Math.random() * 2 - 1) * GP_NOISE;
    Xtr      = [...Xtr, x];
    Ytr      = [...Ytr, y];
    animIdx  = Xtr.length - 1;
    animA    = 0;
    post     = gpPosterior(Xtr, Ytr, Xte);
    needsDraw = true;
    sched(T_OBS);
  }

  function reset() {
    Xtr = []; Ytr = [];
    animIdx = -1; animA = 1;
    post     = gpPosterior([], [], Xte);
    needsDraw = true;
    sched(T_OBS * 0.55);
  }

  /* ════════════════════════════════════════════════════════════════════
     INIT + RESIZE
  ═══════════════════════════════════════════════════════════════════ */
  function init() {
    if (rafId)    cancelAnimationFrame(rafId);
    clearTimeout(obsTimer);
    resizeCanvas();
    Xte      = Array.from({ length: N_TEST }, (_, i) =>
      X_MIN + ((X_MAX - X_MIN) * i) / (N_TEST - 1)
    );
    Xtr = []; Ytr = [];
    animIdx = -1; animA = 1;
    post     = gpPosterior([], [], Xte);
    needsDraw = true;
    rafId    = requestAnimationFrame(loop);
    sched(T_INIT);
  }

  let roTimer;
  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(() => {
      clearTimeout(roTimer);
      roTimer = setTimeout(init, 120);
    });
    ro.observe(canvas);
  } else {
    window.addEventListener('resize', () => {
      clearTimeout(roTimer);
      roTimer = setTimeout(init, 120);
    }, { passive: true });
  }

  init();
}());
