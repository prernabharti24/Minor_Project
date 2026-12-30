# ==============================================================================
# AASHRAY Frontend Dockerfile (React + TypeScript + Vite Dev Server)
# ==============================================================================
FROM node:24-slim

WORKDIR /app

# Copy manifests first for better Docker layer caching
COPY package.json package-lock.json* ./

# Use --force so Linux builds bypass Windows-specific optional devDependency metadata
# while installing the native Linux Rolldown/Vite binaries cleanly

RUN npm install --force --no-audit --no-fund

# Copy frontend source
COPY . .

EXPOSE 5173

# Bind Vite dev server to 0.0.0.0 so host browser and Docker network can reach it
CMD ["npm", "run", "dev", "--", "--host", "0.0.0.0", "--port", "5173"]
