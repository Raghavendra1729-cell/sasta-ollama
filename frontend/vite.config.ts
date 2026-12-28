import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, loadEnv, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { summariseBench } from './src/lib/benchSummary';
import { readBenchFiles } from './scripts/benchFiles';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const VIRTUAL_ID = 'virtual:bench-summary';
const RESOLVED_ID = `\0${VIRTUAL_ID}`;
const benchDir = path.join(root, 'bench/results');

function benchSummaryPlugin(): Plugin {
  return {
    name: 'bench-summary',
    resolveId(id) {
      if (id === VIRTUAL_ID) return RESOLVED_ID;
      return null;
    },
    load(id) {
      if (id !== RESOLVED_ID) return null;
      const summary = summariseBench(readBenchFiles(benchDir));
      return `export default ${JSON.stringify(summary)};`;
    },
    configureServer(server) {
      if (!fs.existsSync(benchDir)) return;
      server.watcher.add(benchDir);
      server.watcher.on('all', (_event, file) => {
        if (path.dirname(file) !== benchDir || !file.endsWith('.json')) return;
        const mod = server.moduleGraph.getModuleById(RESOLVED_ID);
        if (mod) {
          server.moduleGraph.invalidateModule(mod);
          server.ws.send({ type: 'full-reload' });
        }
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  // The same PORT as the server's, from the shell or from .env.
  const { PORT = '8000' } = loadEnv(mode, root, 'PORT');
  const backend = { target: `http://127.0.0.1:${PORT}`, changeOrigin: true };
  return {
    plugins: [react(), benchSummaryPlugin()],
    server: { port: 5173, proxy: { '/v1': backend, '/health': backend } },
  };
});
