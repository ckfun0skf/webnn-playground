import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "/webnn-playground/",
  build: {
    // Experiments are lazy routes; the largest (three.js for the 3D arena, CodeMirror for
    // the environment editor) only load when opened.
    chunkSizeWarningLimit: 1100,
  },
});
