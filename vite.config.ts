import path from 'path';
import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
    const env = loadEnv(mode, '.', '');
    // Every key is defined (empty string if unset) so the browser never sees a bare `process`.
    // LLM_DIRECT_KEY / HF_DIRECT_TOKEN are for LOCAL use only — they end up in the JS bundle.
    const pub = (k: string) => JSON.stringify(env[k] || '');
    return {
      server: {
        port: 3000,
        host: '0.0.0.0',
      },
      plugins: [react()],
      define: {
        'process.env.LLM_DIRECT_KEY': pub('LLM_DIRECT_KEY'),
        'process.env.HF_DIRECT_TOKEN': pub('HF_DIRECT_TOKEN'),
        'process.env.LLM_BASE_URL': pub('LLM_BASE_URL'),
        'process.env.LLM_MODEL': pub('LLM_MODEL'),
        'process.env.IMAGE_MODEL': pub('IMAGE_MODEL'),
        // legacy Gemini service (kept for rollback) — only set these locally
        'process.env.API_KEY': pub('GEMINI_API_KEY'),
        'process.env.GEMINI_API_KEY': pub('GEMINI_API_KEY'),
      },
      resolve: {
        alias: {
          '@': path.resolve(__dirname, '.'),
        }
      }
    };
});
