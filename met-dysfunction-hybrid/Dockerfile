# Multi-stage Docker build for met-dysfunction-hybrid

# Build stage
FROM python:3.11-slim as builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry
ENV POETRY_HOME="/opt/poetry" \
    POETRY_VENV_IN_PROJECT=1 \
    POETRY_NO_INTERACTION=1 \
    POETRY_CACHE_DIR=/tmp/poetry_cache

RUN pip install poetry==1.7.1

# Set work directory
WORKDIR /app

# Copy Poetry files
COPY pyproject.toml poetry.lock ./

# Install dependencies
RUN poetry install --only=main --no-root && rm -rf $POETRY_CACHE_DIR

# Production stage
FROM python:3.11-slim as production

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Set work directory
WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv /app/.venv

# Copy application code
COPY src/ ./src/
COPY configs/ ./configs/
COPY README.md LICENSE ./

# Create directories for data and outputs
RUN mkdir -p data/{raw,interim,processed} \
    models results figs logs \
    && chown -R appuser:appuser /app

# Install the package
COPY pyproject.toml ./
RUN pip install -e .

# Switch to non-root user
USER appuser

# Set default command
CMD ["met-hybrid", "--help"]

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import met_hybrid; print('OK')" || exit 1

# Labels
LABEL maintainer="met-dysfunction-hybrid" \
      version="0.1.0" \
      description="Hybrid mechanistic+ML modeling of metabolic dysfunction" \
      org.opencontainers.image.source="https://github.com/username/met-dysfunction-hybrid"