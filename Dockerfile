# FinAudit-VTF — Google Cloud Run image
#
#   docker build -t finaudit-vtf .
#   docker run -p 8080:8080 -e GEMINI_API_KEY=... finaudit-vtf
#
# Cloud Run injects $PORT (8080 by default); next.config.ts builds a
# self-contained server bundle, so the runtime stage only needs the
# standalone output plus the assets and data files the app reads by path.

FROM oven/bun:1-alpine AS deps
WORKDIR /app
COPY package.json bun.lock ./
RUN bun install --frozen-lockfile

FROM oven/bun:1-alpine AS build
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1 \
    NEXT_OUTPUT=standalone
COPY --from=deps /app/node_modules ./node_modules
COPY . .
RUN bun run build

FROM node:22-alpine AS run
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=8080 \
    HOSTNAME=0.0.0.0

RUN addgroup -S -g 1001 nodejs && adduser -S -u 1001 -G nodejs nextjs

COPY --from=build --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=build --chown=nextjs:nodejs /app/.next/static ./.next/static
COPY --from=build --chown=nextjs:nodejs /app/public ./public
# read at runtime from process.cwd() by lib/tasks.ts — not traced by next build
COPY --from=build --chown=nextjs:nodejs /app/data ./data
COPY --from=build --chown=nextjs:nodejs /app/results ./results

USER nextjs
EXPOSE 8080
CMD ["node", "server.js"]
