/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // In dev, proxy /api/* to the FastAPI backend so the browser sees same-origin.
  // In production, set NEXT_PUBLIC_API_BASE to your deployed FastAPI URL.
  async rewrites() {
    const backend =
      process.env.LEARNOVAX_API_URL || "http://localhost:8000";
    return [{ source: "/api/:path*", destination: `${backend}/:path*` }];
  },
};
module.exports = nextConfig;
