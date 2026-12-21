import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: '/',
  server: {
    proxy: {
      '/run': 'http://127.0.0.1:8765',
      '/identity': 'http://127.0.0.1:8765',
      '/review': 'http://127.0.0.1:8765',
      '/api': 'http://127.0.0.1:8765',
    },
  },
  build: {
    outDir: '../rinko/web',
    emptyOutDir: true,
    assetsInlineLimit: 4096,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ['three'],
          viz: ['d3-scale', 'd3-shape', 'd3-array'],
          motion: ['motion'],
        },
      },
    },
  },
});
