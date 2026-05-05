/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        // Enterprise-leaning palette — slate + electric accent
        brand: {
          50:  "#f0f7ff",
          100: "#e0eefe",
          200: "#bae0fd",
          300: "#7cc7fb",
          400: "#36a9f6",
          500: "#0c8ce8",
          600: "#006fc6",
          700: "#0359a0",
          800: "#074c84",
          900: "#0b416d",
          950: "#072847",
        },
      },
      fontFamily: {
        sans: ['ui-sans-serif', 'system-ui', '-apple-system', 'BlinkMacSystemFont',
               '"Segoe UI"', 'Roboto', '"Helvetica Neue"', 'Arial', 'sans-serif'],
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'Monaco', 'Consolas', 'monospace'],
      },
    },
  },
  plugins: [],
};
