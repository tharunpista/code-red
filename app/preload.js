// The only bridge from the pages to the main process: start the dataset export and hear its progress.
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('codeRed', {
  exportDataset: () => ipcRenderer.invoke('dataset:export'),
  onExportProgress: (cb) => ipcRenderer.on('dataset:progress', (_e, msg) => cb(msg)),
});
