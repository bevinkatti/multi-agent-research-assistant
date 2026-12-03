import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./lib/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
<<<<<<< HEAD
        canvas: "#0B0B0F",
        sidebar: "#0E0E12",
        surface: "#141418",
        elevated: "#1A1A20",
        ink: "#F4F4F5",
        secondary: "#A1A1AA",
        muted: "#71717A",
=======
        canvas: "#0B0E14",
        surface: "#111622",
        elevated: "#161C2C",
        ink: "#F1F5F9",
        secondary: "#94A3B8",
        muted: "#64748B",
>>>>>>> hf/main
      },
      fontFamily: {
        sans: ["var(--font-geist-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-geist-mono)", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
