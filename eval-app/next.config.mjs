/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Native module: must be required at runtime, not bundled.
  serverExternalPackages: ["better-sqlite3"],
};

export default nextConfig;
