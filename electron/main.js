// Electron main process: hosts the original HTML UI and bridges its hot paths
// (MLP forward / train-one) to cuda_engine.dll via FFI (koffi), synchronously,
// because the page's Model.train / Model.forward are synchronous functions.
const { app, BrowserWindow, ipcMain, Menu } = require('electron');
const path = require('path');
const fs = require('fs');

let koffi = null;
let api = null; // native functions, or null when the DLL cannot be loaded
try {
  koffi = require('koffi');
  const dllPath = app.isPackaged
    ? path.join(process.resourcesPath, 'cuda_engine.dll')
    : path.join(__dirname, 'native', 'cuda_engine.dll');
  if (fs.existsSync(dllPath)) {
    const lib = koffi.load(dllPath);
    api = {
      available: lib.func('int ics_available(void *buf, int len)'),
      create: lib.func('void *ics_create(int nLayers, void *layers, void *flatW, void *flatB, int relu)'),
      trainOne: lib.func('void ics_train_one(void *sess, void *x, int label, double lr, double wd)'),
      forward: lib.func('void ics_forward(void *sess, void *x, void *outProbs)'),
      download: lib.func('void ics_download(void *sess, void *flatW, void *flatB)'),
      destroy: lib.func('void ics_destroy(void *sess)'),
    };
  }
} catch (e) {
  api = null;
}

const sessions = new Map(); // id -> { ptr, layers, totalW, totalB }
let nextId = 1;

function f64buf(arr) {
  const a = Float64Array.from(arr);
  return Buffer.from(a.buffer, a.byteOffset, a.byteLength);
}
function readF64(buf, n) {
  return Array.from(new Float64Array(buf.buffer, buf.byteOffset, n));
}

ipcMain.on('cuda:available', (e) => {
  if (!api) { e.returnValue = { ok: false, name: '' }; return; }
  try {
    const buf = Buffer.alloc(256);
    const ok = api.available(buf, 256);
    const name = ok ? buf.toString('utf8').split('\0')[0] : '';
    e.returnValue = { ok: !!ok, name };
  } catch { e.returnValue = { ok: false, name: '' }; }
});

ipcMain.on('cuda:create', (e, cfg) => {
  if (!api) { e.returnValue = 0; return; }
  try {
    const layers = Int32Array.from(cfg.layers);
    const ptr = api.create(
      layers.length,
      Buffer.from(layers.buffer, layers.byteOffset, layers.byteLength),
      f64buf(cfg.flatW), f64buf(cfg.flatB), cfg.relu ? 1 : 0);
    if (!ptr) { e.returnValue = 0; return; }
    const id = nextId++;
    sessions.set(id, { ptr, layers: cfg.layers, totalW: cfg.flatW.length, totalB: cfg.flatB.length });
    e.returnValue = id;
  } catch { e.returnValue = 0; }
});

ipcMain.on('cuda:trainOne', (e, msg) => {
  const s = sessions.get(msg.id);
  if (s && api) {
    try { api.trainOne(s.ptr, f64buf(msg.x), msg.label, msg.lr, msg.wd); } catch { /* fall through */ }
  }
  e.returnValue = true;
});

ipcMain.on('cuda:forward', (e, msg) => {
  const s = sessions.get(msg.id);
  if (!s || !api) { e.returnValue = null; return; }
  try {
    const nout = s.layers[s.layers.length - 1];
    const out = Buffer.alloc(nout * 8);
    api.forward(s.ptr, f64buf(msg.x), out);
    e.returnValue = readF64(out, nout);
  } catch { e.returnValue = null; }
});

ipcMain.on('cuda:download', (e, msg) => {
  const s = sessions.get(msg.id);
  if (!s || !api) { e.returnValue = null; return; }
  try {
    const w = Buffer.alloc(s.totalW * 8);
    const b = Buffer.alloc(s.totalB * 8);
    api.download(s.ptr, w, b);
    e.returnValue = { flatW: readF64(w, s.totalW), flatB: readF64(b, s.totalB) };
  } catch { e.returnValue = null; }
});

ipcMain.on('cuda:destroy', (e, msg) => {
  const s = sessions.get(msg.id);
  if (s && api) { try { api.destroy(s.ptr); } catch { /* ignore */ } sessions.delete(msg.id); }
  e.returnValue = true;
});

function createWindow() {
  const win = new BrowserWindow({
    width: 1320,
    height: 900,
    title: '画像分類スタジオ｜画像判定AI（Electron / CUDA）',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  win.loadFile(path.join(__dirname, 'index.html'));
}

app.whenReady().then(() => {
  Menu.setApplicationMenu(null);
  createWindow();
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
