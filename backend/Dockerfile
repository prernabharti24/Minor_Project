# ==============================================================================
# AASHRAY Backend Dockerfile (FastAPI + Uvicorn + Elmer FEM CLI + OpenCV)
# ==============================================================================
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DISABLE_SQLALCHEMY_CEXT=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install Python 3.12, OpenCV runtime libs, and Elmer FEM CLI (ElmerSolver + ElmerGrid)
# Note: elmerfem-csc installs headless solver/grid tools without X11/ElmerGUI desktop bloat.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-pip \
        software-properties-common \
        ca-certificates \
        curl \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && add-apt-repository -y ppa:elmer-csc-ubuntu/elmer-csc-ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends elmerfem-csc \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies in an isolated virtual environment
COPY requirements.txt /app/backend/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy backend source code as the `backend` Python package
COPY . /app/backend/

# Ensure persistent runtime directories exist
RUN mkdir -p /app/backend/uploads/datasheets \
             /app/backend/thermal_simulation/simulations \
             /app/backend/reports

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

# Run FastAPI via Uvicorn with hot reload for development
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "/app/backend"]
