import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// The recorded demo. Relative paths, so the folder works at any address of a static host.
export default defineConfig({
  root: 'demo',
  base: './',
  plugins: [react()],
  build: { outDir: '../dist-demo', emptyOutDir: true },
  preview: { port: 4173, strictPort: true },
});
