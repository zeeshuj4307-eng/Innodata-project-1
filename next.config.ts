import type { NextConfig } from "next";

const config: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  // self-contained server bundle for Cloud Run (see Dockerfile); unset for
  // the Workers/OpenNext build so the adapter keeps the default output
  output: process.env.NEXT_OUTPUT === "standalone" ? "standalone" : undefined,
};

export default config;
