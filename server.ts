import express from 'express';
import { createProxyMiddleware } from 'http-proxy-middleware';
import { spawn, ChildProcess } from 'child_process';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const DEFAULT_SPAWN_PORT = Number(process.env.BACKEND_PORT || 8001);
let activeBackendUrl = process.env.BACKEND_URL || `http://127.0.0.1:${DEFAULT_SPAWN_PORT}`;
let backendReady = false;

let pythonProc: ChildProcess | null = null;

async function isSolarForecastBackendAlive(baseUrl: string): Promise<boolean> {
  try {
    const res = await fetch(`${baseUrl}/api/health`);
    if (!res.ok) return false;
    const body = (await res.json()) as { service?: string };
    return body?.service === 'SOLAR FORECAST AI FastAPI';
  } catch {
    return false;
  }
}

async function ensurePythonBackend(): Promise<void> {
  if (await isSolarForecastBackendAlive('http://127.0.0.1:8000')) {
    activeBackendUrl = 'http://127.0.0.1:8000';
    backendReady = true;
    console.log(`[SOLAR FORECAST AI] Connected to existing FastAPI backend at ${activeBackendUrl}`);
    return;
  }
  if (await isSolarForecastBackendAlive(activeBackendUrl)) {
    backendReady = true;
    console.log(`[SOLAR FORECAST AI] Connected to existing FastAPI backend at ${activeBackendUrl}`);
    return;
  }

  const backendDir = path.resolve(__dirname, 'backend');
  const venvPython = path.join(backendDir, 'venv', 'bin', 'python');
  const winVenvPython = path.join(backendDir, 'venv', 'Scripts', 'python.exe');
  const pythonBin = fs.existsSync(venvPython)
    ? venvPython
    : fs.existsSync(winVenvPython)
      ? winVenvPython
      : 'python3';

  activeBackendUrl = `http://127.0.0.1:${DEFAULT_SPAWN_PORT}`;
  console.log(`[SOLAR FORECAST AI] Spawning FastAPI backend (${pythonBin}) on port ${DEFAULT_SPAWN_PORT}...`);

  pythonProc = spawn(
    pythonBin,
    ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', String(DEFAULT_SPAWN_PORT)],
    {
      cwd: backendDir,
      stdio: 'inherit',
      env: {
        ...process.env,
        OMP_NUM_THREADS: '2',
        TF_NUM_INTRAOP_THREADS: '2',
        TF_NUM_INTEROP_THREADS: '1',
      },
    },
  );

  pythonProc.on('exit', (code) => {
    console.error(`[SOLAR FORECAST AI] Python backend exited with code ${code}`);
    pythonProc = null;
    backendReady = false;
  });

  for (let i = 0; i < 60; i++) {
    if (await isSolarForecastBackendAlive(activeBackendUrl)) {
      backendReady = true;
      console.log(`[SOLAR FORECAST AI] FastAPI backend ready at ${activeBackendUrl}`);
      return;
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  console.warn('[SOLAR FORECAST AI] FastAPI backend still starting; proxy will forward requests as ready.');
}

async function startServer() {
  ensurePythonBackend().catch((err) => {
    console.error('[SOLAR FORECAST AI] Python backend startup error:', err);
  });

  const app = express();

  const apiProxy = createProxyMiddleware({
    pathFilter: '/api',
    target: activeBackendUrl,
    router: () => activeBackendUrl,
    changeOrigin: true,
    ws: true,
    proxyTimeout: 120000,
    timeout: 120000,
    on: {
      error: (_err, _req, res: any) => {
        if (res && typeof res.status === 'function' && !res.headersSent) {
          res.status(503).json({
            detail: backendReady
              ? 'FastAPI backend connection interrupted.'
              : 'FastAPI ML backend is starting up. Please retry in a moment.',
          });
        }
      },
    },
  });

  app.use(apiProxy);

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`[SOLAR FORECAST AI] Gateway listening on http://0.0.0.0:${PORT}`);
  });

  server.on('upgrade', (req, socket, head) => {
    if (req.url && req.url.startsWith('/api')) {
      apiProxy.upgrade(req, socket as any, head);
    }
  });

  const shutdown = () => {
    server.close();
    if (pythonProc) {
      pythonProc.kill('SIGTERM');
    }
    process.exit(0);
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

startServer().catch((err) => {
  console.error('[SOLAR FORECAST AI] Fatal server error:', err);
  process.exit(1);
});
