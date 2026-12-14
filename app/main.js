// CODE RED desktop app (Electron). Serves the project folder over a private app:// scheme, because
// Chromium refuses ES-module imports (Three.js) from file://, and opens the simulator in a native window.
const { app, BrowserWindow, Menu, ipcMain, net, protocol, shell } = require('electron');
const path = require('path');
const { pathToFileURL } = require('url');
const { runExport } = require('./dataset-export');

const ROOT = path.resolve(__dirname, '..');
const PAGES = { simulator: 'app://code-red/web/simulation.html', pipeline: 'app://code-red/web/pipeline.html', mocap: 'app://code-red/web/mocap.html', teach: 'app://code-red/web/teach.html', humanArm: 'app://code-red/web/human-arm.html', dataset: 'app://code-red/web/dataset.html' };

protocol.registerSchemesAsPrivileged([{ scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true } }]);

// Map app://code-red/<path> to a file under ROOT; anything resolving outside ROOT is refused.
function serve(request) {
  const rel = decodeURIComponent(new URL(request.url).pathname);
  const file = path.resolve(ROOT, '.' + rel);
  if (file !== ROOT && !file.startsWith(ROOT + path.sep)) return new Response('forbidden', { status: 403 });
  return net.fetch(pathToFileURL(file).toString());
}

function menu(win) {
  const go = (url) => () => win.loadURL(url);
  return Menu.buildFromTemplate([
    { label: 'View', submenu: [
      { label: 'G1 Simulator', accelerator: 'CmdOrCtrl+1', click: go(PAGES.simulator) },
      { label: 'Human-video pipeline', accelerator: 'CmdOrCtrl+2', click: go(PAGES.pipeline) },
      { label: 'Body mocap (real video → 3D)', accelerator: 'CmdOrCtrl+3', click: go(PAGES.mocap) },
      { label: 'Teach by demonstration (mocap → skill → sim)', accelerator: 'CmdOrCtrl+4', click: go(PAGES.teach) },
      { label: 'Human arm (move the robot with your arms)', accelerator: 'CmdOrCtrl+5', click: go(PAGES.humanArm) },
      { label: 'Dataset export (GR00T / Isaac Lab)', accelerator: 'CmdOrCtrl+6', click: go(PAGES.dataset) },
      { type: 'separator' }, { role: 'reload' }, { role: 'togglefullscreen' }, { role: 'toggleDevTools' },
      { type: 'separator' }, { role: 'quit' },
    ] },
  ]);
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1500, height: 950, backgroundColor: '#0d1012', title: 'CODE RED · H2R-Sort (synthetic)',
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true, preload: path.join(__dirname, 'preload.js') },
  });
  // links between the two views stay in the app; anything else opens in the system browser
  win.webContents.setWindowOpenHandler(({ url }) => { shell.openExternal(url); return { action: 'deny' }; });
  win.webContents.on('will-navigate', (e, url) => {
    if (!url.startsWith('app://code-red/')) { e.preventDefault(); shell.openExternal(url); }
  });
  Menu.setApplicationMenu(menu(win));
  win.loadURL(PAGES.simulator);
}

// Dataset view's "Generate dataset" button. One export at a time; only our own pages may start it.
let exporting = null;
ipcMain.handle('dataset:export', async (event) => {
  if (!event.senderFrame || !event.senderFrame.url.startsWith('app://code-red/')) throw new Error('not allowed');
  if (exporting) throw new Error('an export is already running');
  const send = (msg) => { if (!event.sender.isDestroyed()) event.sender.send('dataset:progress', msg); };
  exporting = runExport(ROOT, { onProgress: send });
  try { return await exporting; } finally { exporting = null; }
});

app.whenReady().then(() => {
  protocol.handle('app', serve);
  createWindow();
  app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
