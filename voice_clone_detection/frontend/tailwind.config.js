/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#0b1220', panel: '#111b2d', line: '#22314a',
        muted: '#8291aa', accent: '#52a8ff', mint: '#55dbb1',
      },
      fontFamily: {
        sans: ['DM Sans', 'sans-serif'],
        display: ['Space Grotesk', 'sans-serif'],
      },
      boxShadow: { glow: '0 0 40px rgba(57, 155, 255, .12)' },
    },
  },
  plugins: [],
}
