import type { Config } from "tailwindcss";
import animate from "tailwindcss-animate";

const token = (name: string) => `rgb(var(--m-${name}) / <alpha-value>)`;

export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: "Inter, system-ui, sans-serif",
        mono: "'JetBrains Mono', Consolas, monospace",
      },
      colors: {
        paper: token("paper"),
        surface: token("surface"),
        raised: token("raised"),
        line: token("line"),
        ink: {
          DEFAULT: token("ink"),
          dim: token("ink-dim"),
          muted: token("ink-muted"),
        },
        blue: token("blue"),
        green: token("green"),
        red: token("red"),
      },
    },
  },
  plugins: [animate],
} satisfies Config;
