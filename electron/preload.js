// Exposes a synchronous CUDA bridge to the page (the HTML's Model.train /
// Model.forward are synchronous, so the bridge uses sendSync IPC).
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('cudaBridge', {
  available: () => ipcRenderer.sendSync('cuda:available'),
  create: (cfg) => ipcRenderer.sendSync('cuda:create', cfg),
  trainOne: (id, x, label, lr, wd) => ipcRenderer.sendSync('cuda:trainOne', { id, x, label, lr, wd }),
  forward: (id, x) => ipcRenderer.sendSync('cuda:forward', { id, x }),
  download: (id) => ipcRenderer.sendSync('cuda:download', { id }),
  destroy: (id) => ipcRenderer.sendSync('cuda:destroy', { id }),
});
