/* Calipers: on-screen ECG dividers over a strip image.
 *
 * No dependencies, no network; works from file:// in Safari, Chrome and Firefox.
 * All state lives in the strip's own pixel coordinates (RenderMeta width_px x height_px).
 * The overlay SVG uses that as its viewBox, so CSS scaling of the image never changes a
 * measurement: pointer positions are converted with (displayed size / natural size).
 *
 *   var cal = new Caliper(stageEl, {px_per_mm, speed_mm_s, gain_mm_mv, width_px, height_px,
 *                                   x0_px, x1_px, grid_x0_px, grid_y0_px},
 *                         {readout: el, onChange: fn, onToggle: fn});
 *
 * Stage markup: <div class="cal-stage" tabindex="0"><img class="cal-img"><svg class="cal-svg">
 *               </svg><div class="cal-tag"></div><canvas class="cal-loupe"></canvas></div>
 */
(function (root) {
  'use strict';

  var HIT_CSS = 14;        // grab a line within this many CSS px
  var LOUPE_CSS = 176;     // loupe diameter, CSS px
  var LOUPE_ZOOM = 3;      // magnification relative to the displayed strip
  var DV_MIN_MM = 0.5;     // the vertical (mV) caliper shows from this |dy| upward
  var CAL_RGB = '#1b64be';

  function num(v, d) {
    if (v === null || v === undefined || !isFinite(v)) return '—';
    var s = v.toFixed(d);
    if (parseFloat(s) === 0) s = s.replace('-', '');
    return s;
  }
  function signed(v, d) {
    var s = num(v, d);
    if (s !== '—' && parseFloat(s) > 0) s = '+' + s;
    return s;
  }
  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }

  function Caliper(stage, cal, opts) {
    this.stage = stage;
    this.img = stage.querySelector('img');
    this.svg = stage.querySelector('svg');
    this.tag = stage.querySelector('.cal-tag');
    this.loupe = stage.querySelector('canvas');
    this.NS = this.svg.namespaceURI;           // SVG namespace, read from the inline element
    this.opts = opts || {};
    this.W = +cal.width_px; this.H = +cal.height_px;
    this.ppm = +cal.px_per_mm;
    this.speed = +cal.speed_mm_s || 25; this.gain = +cal.gain_mm_mv || 10;
    this.gx0 = +(cal.grid_x0_px || 0); this.gy0 = +(cal.grid_y0_px || 0);
    this.tx0 = isFinite(+cal.x0_px) ? +cal.x0_px : 0;
    this.tx1 = isFinite(+cal.x1_px) && +cal.x1_px > this.tx0 ? +cal.x1_px : this.W;
    this.pts = []; this.active = 0; this.drag = -1; this.fresh = false; this.off = {x: 0, y: 0};
    this.snap = false; this.showLoupe = true; this.march = false;
    this.hover = null; this.loupeTimer = 0;
    this.svg.setAttribute('viewBox', '0 0 ' + this.W + ' ' + this.H);
    this.svg.setAttribute('preserveAspectRatio', 'none');
    this._bind();
    this.render();
  }

  Caliper.prototype._rect = function () {
    var r = this.img.getBoundingClientRect();
    return {r: r, s: this.W / (r.width || this.W)};   // s = strip px per CSS px
  };
  Caliper.prototype._toStrip = function (e) {
    var q = this._rect();
    return {x: clamp((e.clientX - q.r.left) * q.s, 0, this.W),
            y: clamp((e.clientY - q.r.top) * (this.H / (q.r.height || this.H)), 0, this.H)};
  };
  Caliper.prototype._snapPt = function (p) {
    if (!this.snap) return {x: p.x, y: p.y};
    var m = this.ppm;
    return {x: clamp(this.gx0 + Math.round((p.x - this.gx0) / m) * m, 0, this.W),
            y: clamp(this.gy0 + Math.round((p.y - this.gy0) / m) * m, 0, this.H)};
  };

  Caliper.prototype._bind = function () {
    var self = this, st = this.stage;
    st.addEventListener('pointerdown', function (e) { self._down(e); });
    st.addEventListener('pointermove', function (e) { self._move(e); });
    st.addEventListener('pointerup', function (e) { self._up(e); });
    st.addEventListener('pointercancel', function (e) { self._up(e); });
    st.addEventListener('pointerleave', function () {
      self.hover = null;
      if (self.drag < 0) self._hideLoupe();
    });
    st.addEventListener('keydown', function (e) { self._key(e); });
    st.addEventListener('dragstart', function (e) { e.preventDefault(); });
    var rerender = function () { self.render(); };
    if (root.ResizeObserver) { new root.ResizeObserver(rerender).observe(this.img); }
    else { root.addEventListener('resize', rerender); }
    this.img.addEventListener('load', rerender);
  };

  Caliper.prototype._nearest = function (p) {
    var q = this._rect(), best = -1, bd = HIT_CSS * q.s;
    for (var i = 0; i < this.pts.length; i++) {
      var d = Math.abs(this.pts[i].x - p.x);
      if (d <= bd) { bd = d; best = i; }
    }
    return best;
  };

  Caliper.prototype._down = function (e) {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    try { this.stage.focus({preventScroll: true}); } catch (err) { this.stage.focus(); }
    var raw = this._toStrip(e), hit = this._nearest(raw);
    if (hit >= 0) {
      this.drag = hit; this.active = hit;
      this.off = {x: this.pts[hit].x - raw.x, y: this.pts[hit].y - raw.y};
      this.fresh = false;
    } else {
      var p = this._snapPt(raw);
      this.off = {x: 0, y: 0};
      if (this.pts.length === 1) { this.pts.push(p); this.fresh = false; }
      else { this.pts = [p, {x: p.x, y: p.y}]; this.fresh = true; }
      this.drag = 1; this.active = 1;
    }
    try { this.stage.setPointerCapture(e.pointerId); } catch (err) { /* old Safari */ }
    e.preventDefault();
    this.hover = raw;
    this.render(); this._emit(); this._drawLoupe(this.pts[this.drag]);
  };

  Caliper.prototype._move = function (e) {
    var raw = this._toStrip(e);
    this.hover = raw;
    if (this.drag >= 0) {
      this.pts[this.drag] = this._snapPt({x: raw.x + this.off.x, y: raw.y + this.off.y});
      this.render(); this._emit();
      this._drawLoupe(this.pts[this.drag]);
    } else if (e.pointerType !== 'touch') {
      this._drawLoupe(this.snap ? this._snapPt(raw) : raw);
    }
  };

  Caliper.prototype._up = function (e) {
    if (this.drag < 0) return;
    var q = this._rect();
    if (this.fresh && this.pts.length === 2) {
      var a = this.pts[0], b = this.pts[1];
      if (Math.abs(a.x - b.x) < 3 * q.s && Math.abs(a.y - b.y) < 3 * q.s) {
        this.pts = [a]; this.active = 0;   // a click: anchor A, next click places B
      }
    }
    this.drag = -1; this.fresh = false;
    try { this.stage.releasePointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    if (e.pointerType === 'touch') this._hideLoupe();
    this.render(); this._emit();
  };

  Caliper.prototype._key = function (e) {
    var k = e.key, m = this.ppm, step = (e.shiftKey || this.snap) ? m : 1, handled = true;
    if (k === 'ArrowLeft' || k === 'ArrowRight' || k === 'ArrowUp' || k === 'ArrowDown') {
      if (!this.pts.length) {
        this.pts.push(this._snapPt({x: (this.tx0 + this.tx1) / 2, y: this.H / 2})); this.active = 0;
      }
      var p = this.pts[this.active];
      if (k === 'ArrowLeft') p.x -= step;
      if (k === 'ArrowRight') p.x += step;
      if (k === 'ArrowUp') p.y -= step;
      if (k === 'ArrowDown') p.y += step;
      p.x = clamp(p.x, 0, this.W); p.y = clamp(p.y, 0, this.H);
      if (this.snap) this.pts[this.active] = this._snapPt(p);
      this.render(); this._emit(); this._flashLoupe();
    } else if (k === ' ' || k === 'Spacebar') {
      if (this.pts.length === 2) { this.active = 1 - this.active; this.render(); this._flashLoupe(); }
    } else if (k === 'Escape' || k === 'Delete' || k === 'Backspace') {
      this.clear();
    } else if (k === 'g' || k === 'G') {
      this.setSnap(!this.snap, true);
    } else if (k === 'm' || k === 'M') {
      this.setLoupe(!this.showLoupe, true);
    } else {
      handled = false;
    }
    if (handled) e.preventDefault();
  };

  /* ---- public API ---------------------------------------------------------------- */
  Caliper.prototype.clear = function () {
    this.pts = []; this.active = 0; this.drag = -1;
    this._hideLoupe(); this.render(); this._emit();
  };
  Caliper.prototype.swap = function () {
    if (this.pts.length === 2) { this.active = 1 - this.active; this.render(); }
  };
  Caliper.prototype.setSnap = function (on, fromKey) {
    this.snap = !!on;
    if (this.snap) {
      for (var i = 0; i < this.pts.length; i++) this.pts[i] = this._snapPt(this.pts[i]);
    }
    this.render(); this._emit();
    if (fromKey && this.opts.onToggle) this.opts.onToggle('snap', this.snap);
  };
  Caliper.prototype.setLoupe = function (on, fromKey) {
    this.showLoupe = !!on;
    if (!on) this._hideLoupe();
    if (fromKey && this.opts.onToggle) this.opts.onToggle('loupe', this.showLoupe);
  };
  Caliper.prototype.setMarch = function (on) { this.march = !!on; this.render(); };
  Caliper.prototype.setCalibration = function (speed, gain) {
    if (speed) this.speed = +speed;
    if (gain) this.gain = +gain;
    this.render(); this._emit();
  };

  Caliper.prototype.measurement = function () {
    var n = this.pts.length, out = {n: n, active: this.active, speed_mm_s: this.speed,
                                    gain_mm_mv: this.gain};
    if (n < 2) return out;
    var a = this.pts[0], b = this.pts[1], m = this.ppm;
    out.dx_px = Math.abs(b.x - a.x);
    out.dx_mm = out.dx_px / m;
    out.dt_ms = out.dx_mm / this.speed * 1000;
    out.rate_bpm = out.dt_ms >= 20 ? 60000 / out.dt_ms : null;
    out.dy_px = a.y - b.y;                  // B above A is positive
    out.dy_mm = out.dy_px / m;
    out.dmv = out.dy_mm / this.gain;
    out.has_dv = Math.abs(out.dy_mm) >= DV_MIN_MM;
    return out;
  };

  Caliper.prototype._emit = function () {
    var mm = this.measurement(), ro = this.opts.readout;
    if (ro) {
      var set = function (key, text) {
        var els = ro.querySelectorAll('[data-cal-out="' + key + '"]');
        for (var i = 0; i < els.length; i++) els[i].textContent = text;
      };
      var two = mm.n === 2;
      set('dt', two ? num(mm.dt_ms, 0) : '—');
      set('rate', two ? num(mm.rate_bpm, 1) : '—');
      set('dv', two ? signed(mm.dmv, 2) : '—');
      set('dxmm', two ? num(mm.dx_mm, 1) : '—');
      set('dymm', two ? signed(mm.dy_mm, 1) : '—');
      set('state', mm.n === 0 ? 'Drag across the strip to place calipers A and B.'
          : (mm.n === 1 ? 'Line A placed. Click or drag again to place line B.'
          : 'Active line: ' + (mm.active === 0 ? 'A' : 'B') + '. Drag a line to move it.'));
    }
    if (this.opts.onChange) this.opts.onChange(mm);
  };

  /* ---- drawing ------------------------------------------------------------------- */
  Caliper.prototype._el = function (tag, attrs, parent) {
    var el = document.createElementNS(this.NS, tag);
    for (var k in attrs) if (Object.prototype.hasOwnProperty.call(attrs, k)) el.setAttribute(k, attrs[k]);
    (parent || this.svg).appendChild(el);
    return el;
  };
  Caliper.prototype._line = function (x1, y1, x2, y2, cls, g) {
    // white halo under the coloured stroke keeps the line visible on trace and grid
    this._el('line', {x1: x1, y1: y1, x2: x2, y2: y2, 'class': 'cal-halo ' + cls,
                      'vector-effect': 'non-scaling-stroke'}, g);
    return this._el('line', {x1: x1, y1: y1, x2: x2, y2: y2, 'class': 'cal-stroke ' + cls,
                             'vector-effect': 'non-scaling-stroke'}, g);
  };

  Caliper.prototype.render = function () {
    var svg = this.svg, q = this._rect(), s = q.s, H = this.H, i;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var g = this._el('g', {});
    var two = this.pts.length === 2, a = this.pts[0], b = this.pts[1];
    var mm = this.measurement();

    if (two && this.march && mm.dx_px >= this.ppm) {
      var dx = mm.dx_px, lo = Math.min(a.x, b.x), hi = Math.max(a.x, b.x);
      for (var x = lo - dx; x >= this.tx0 - 0.5; x -= dx) this._line(x, 0, x, H, 'cal-ghost', g);
      for (x = hi + dx; x <= this.tx1 + 0.5; x += dx) this._line(x, 0, x, H, 'cal-ghost', g);
    }
    var yb = 0;
    if (two) {
      var xl = Math.min(a.x, b.x), xr = Math.max(a.x, b.x);
      yb = clamp(Math.min(a.y, b.y) - 30 * s, 40 * s, H - 6 * s);
      if (xr - xl > 2 * s) {
        this._line(xl, yb, xr, yb, 'cal-bridge', g);
        this._line(xl, yb - 6 * s, xl, yb + 6 * s, 'cal-bridge', g);
        this._line(xr, yb - 6 * s, xr, yb + 6 * s, 'cal-bridge', g);
      }
      if (mm.has_dv) {
        var ext = 34 * s;
        this._line(xl - ext, a.y, xr + ext, a.y, 'cal-level', g);
        this._line(xl - ext, b.y, xr + ext, b.y, 'cal-level', g);
      }
    }
    for (i = 0; i < this.pts.length; i++) {
      var p = this.pts[i], act = (i === this.active) && this.pts.length > 1;
      this._line(p.x, 0, p.x, H, 'cal-line' + (act ? ' is-active' : ''), g);
      this._el('circle', {cx: p.x, cy: p.y, r: (act ? 6.5 : 5.5) * s,
                          'class': 'cal-handle' + (act ? ' is-active' : '')}, g);
      var t = this._el('text', {x: p.x + 6 * s, y: 16 * s, 'class': 'cal-letter',
                                'font-size': 14 * s}, g);
      t.textContent = i === 0 ? 'A' : 'B';
    }
    this._renderTag(mm, yb, q);
  };

  Caliper.prototype._renderTag = function (mm, yb, q) {
    var tag = this.tag;
    if (!tag) return;
    if (mm.n !== 2 || (mm.dx_mm < 1 && !mm.has_dv)) { tag.hidden = true; return; }
    while (tag.firstChild) tag.removeChild(tag.firstChild);
    var add = function (cls, text) {
      var sp = document.createElement('span'); sp.className = cls; sp.textContent = text;
      tag.appendChild(sp);
    };
    if (mm.dx_mm >= 1) {
      add('cal-tag-main', num(mm.dt_ms, 0) + ' ms');
      if (mm.rate_bpm) add('cal-tag-sub', num(mm.rate_bpm, 0) + ' bpm');
    }
    if (mm.has_dv) add(mm.dx_mm >= 1 ? 'cal-tag-sub' : 'cal-tag-main', signed(mm.dmv, 2) + ' mV');
    var a = this.pts[0], b = this.pts[1];
    tag.style.left = ((a.x + b.x) / 2 / this.W * 100) + '%';
    tag.style.top = (yb / this.H * 100) + '%';
    tag.hidden = false;
  };

  Caliper.prototype._hideLoupe = function () {
    if (this.loupe) this.loupe.hidden = true;
  };
  Caliper.prototype._flashLoupe = function () {
    var self = this, p = this.pts[this.active];
    if (!p) return;
    this._drawLoupe(p);
    clearTimeout(this.loupeTimer);
    this.loupeTimer = setTimeout(function () { if (!self.hover && self.drag < 0) self._hideLoupe(); }, 1400);
  };

  Caliper.prototype._drawLoupe = function (c) {
    var cv = this.loupe, img = this.img;
    if (!cv || !this.showLoupe || !c) return;
    var q = this._rect(), D = LOUPE_CSS, dpr = root.devicePixelRatio || 1;
    if (cv.width !== Math.round(D * dpr)) {
      cv.width = cv.height = Math.round(D * dpr);
      cv.style.width = cv.style.height = D + 'px';
    }
    var ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var z = LOUPE_ZOOM / q.s;               // loupe CSS px per strip px
    var half = D / 2 / z, sx0 = c.x - half, sy0 = c.y - half, sw = 2 * half;
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, D, D);
    var nw = img.naturalWidth, nh = img.naturalHeight;
    if (nw && nh) {
      var kx = nw / this.W, ky = nh / this.H;
      // Clip the source rectangle to the image: Safari draws nothing for out-of-bounds sources.
      var ax = Math.max(0, sx0), ay = Math.max(0, sy0);
      var bx = Math.min(this.W, sx0 + sw), by = Math.min(this.H, sy0 + sw);
      if (bx > ax && by > ay) {
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, ax * kx, ay * ky, (bx - ax) * kx, (by - ay) * ky,
                      (ax - sx0) * z, (ay - sy0) * z, (bx - ax) * z, (by - ay) * z);
      }
    }
    for (var i = 0; i < this.pts.length; i++) {
      var p = this.pts[i], lx = (p.x - sx0) * z, ly = (p.y - sy0) * z;
      if (lx < -2 || lx > D + 2) continue;
      ctx.strokeStyle = 'rgba(255,255,255,0.85)'; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, D); ctx.stroke();
      ctx.strokeStyle = CAL_RGB; ctx.lineWidth = (i === this.active && this.pts.length > 1) ? 2.5 : 1.5;
      ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, D); ctx.stroke();
      if (ly > -6 && ly < D + 6) {
        ctx.beginPath(); ctx.arc(lx, ly, 4, 0, 2 * Math.PI); ctx.fillStyle = CAL_RGB; ctx.fill();
      }
    }
    // centre cross with a gap, so the pixel under the pointer stays visible
    ctx.strokeStyle = 'rgba(25,25,25,0.7)'; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(D / 2 - 14, D / 2); ctx.lineTo(D / 2 - 4, D / 2);
    ctx.moveTo(D / 2 + 4, D / 2); ctx.lineTo(D / 2 + 14, D / 2);
    ctx.moveTo(D / 2, D / 2 - 14); ctx.lineTo(D / 2, D / 2 - 4);
    ctx.moveTo(D / 2, D / 2 + 4); ctx.lineTo(D / 2, D / 2 + 14);
    ctx.stroke();
    // 1 mm scale bar
    var bar = this.ppm * z, y0 = D - 30, x0 = D / 2 - bar / 2;
    ctx.fillStyle = 'rgba(255,255,255,0.85)'; ctx.fillRect(x0 - 6, y0 - 14, bar + 12, 24);
    ctx.fillStyle = '#191919'; ctx.fillRect(x0, y0 + 2, bar, 3);
    ctx.font = '11px system-ui, -apple-system, "Segoe UI", sans-serif';
    ctx.textAlign = 'center'; ctx.fillText('1 mm · ' + LOUPE_ZOOM + '×', D / 2, y0 - 2);

    var px = c.x / q.s, py = c.y / q.s, gap = 26;
    var left = px + gap, top = py - D - gap;
    if (left + D > q.r.width) left = px - D - gap;
    if (top < -D * 0.6) top = py + gap;
    cv.style.left = left + 'px'; cv.style.top = top + 'px';
    cv.hidden = false;
  };

  Caliper.fmt = {num: num, signed: signed};

  /* Wire checkboxes [data-cal-toggle] and buttons [data-cal-action] inside `scope`. */
  Caliper.wire = function (cal, scope) {
    var boxes = scope.querySelectorAll('[data-cal-toggle]');
    var apply = function (name, on) {
      if (name === 'snap') cal.setSnap(on);
      else if (name === 'loupe') cal.setLoupe(on);
      else if (name === 'march') cal.setMarch(on);
    };
    for (var i = 0; i < boxes.length; i++) {
      (function (box) {
        apply(box.getAttribute('data-cal-toggle'), box.checked);
        box.addEventListener('change', function () { apply(box.getAttribute('data-cal-toggle'), box.checked); });
      })(boxes[i]);
    }
    cal.opts.onToggle = function (name, on) {
      var b = scope.querySelector('[data-cal-toggle="' + name + '"]');
      if (b) b.checked = on;
    };
    var btns = scope.querySelectorAll('[data-cal-action]');
    for (var j = 0; j < btns.length; j++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          var act = btn.getAttribute('data-cal-action');
          if (act === 'clear') cal.clear();
          if (act === 'swap') cal.swap();
          cal.stage.focus();
        });
      })(btns[j]);
    }
    cal._emit();
  };

  root.Caliper = Caliper;
})(window);
