/* Electron/CUDA bridge patch for the original page.
   When a CUDA device is available, Model.train / Model.forward are routed to
   the native CUDA engine (weights are uploaded once per model object and
   downloaded back whenever the page reads them). Everything else - training
   loop, augmentation, replay, samples, JSON - stays exactly as the original.
   Without a bridge or GPU, the page works exactly as in a browser. */
(function () {
  var badge = document.createElement('span');
  badge.style.cssText = 'font-size:.8rem;color:var(--muted);border:1px solid var(--border);border-radius:999px;padding:3px 10px;';
  var nav = document.querySelector('.topbar nav');
  if (nav) nav.appendChild(badge);

  var B = window.cudaBridge;
  if (!B) { badge.textContent = 'ブラウザモード（CPU）'; return; }
  var info = null;
  try { info = B.available(); } catch (e) { info = null; }
  if (!info || !info.ok) { badge.textContent = 'CPUモード（GPU未検出）'; return; }
  badge.textContent = 'CUDA: ' + info.name;
  badge.style.color = '#67ddc4';
  badge.style.borderColor = '#67ddc4';

  var sessionId = 0, sessionModel = null, dirty = false;
  var failedFor = (typeof WeakSet === 'function') ? new WeakSet() : null;

  function flatten(m) {
    var flatW = [], flatB = [];
    m.W.forEach(function (Wl) { Wl.forEach(function (row) { row.forEach(function (v) { flatW.push(v); }); }); });
    m.B.forEach(function (b) { b.forEach(function (v) { flatB.push(v); }); });
    return { layers: m.layers.slice(), flatW: flatW, flatB: flatB, relu: m.act === 'relu' };
  }
  function unflatten(m, d) {
    var wk = 0, bk = 0;
    m.W.forEach(function (Wl) { Wl.forEach(function (row) { for (var j = 0; j < row.length; j++) row[j] = d.flatW[wk++]; }); });
    m.B.forEach(function (b) { for (var i = 0; i < b.length; i++) b[i] = d.flatB[bk++]; });
  }
  function ensureSession(m) {
    if (sessionModel === m && sessionId) return sessionId;
    if (failedFor && failedFor.has(m)) return 0;
    if (sessionId) { try { B.destroy(sessionId); } catch (e) {} sessionId = 0; }
    var id = 0;
    try { id = B.create(flatten(m)); } catch (e) { id = 0; }
    if (!id) { if (failedFor) failedFor.add(m); sessionModel = null; return 0; }
    sessionId = id; sessionModel = m; dirty = false;
    return sessionId;
  }
  function syncBack() {
    if (!sessionId || !dirty || !sessionModel) return;
    try {
      var d = B.download(sessionId);
      if (d) { unflatten(sessionModel, d); dirty = false; }
    } catch (e) { /* keep JS-side weights as-is */ }
  }

  var origTrain = Model.train, origForward = Model.forward, origIsFinite = Model.isFinite;

  Model.train = function (m, x, label, lr, wd) {
    var id = ensureSession(m);
    if (!id) { origTrain(m, x, label, lr, wd); return; }
    B.trainOne(id, Array.prototype.slice.call(x), label, lr, wd);
    dirty = true;
  };
  Model.forward = function (m, x) {
    if (sessionModel === m && sessionId) {
      var probs = null;
      try { probs = B.forward(sessionId, Array.prototype.slice.call(x)); } catch (e) { probs = null; }
      if (probs && probs.length === m.layers[m.layers.length - 1]) {
        // Callers only use the last activation (softmax output).
        return [x, probs];
      }
    }
    return origForward(m, x);
  };
  Model.isFinite = function (m) {
    if (sessionModel === m) syncBack();
    return origIsFinite(m);
  };
})();
