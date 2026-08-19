FROM python:3.13-slim

WORKDIR /app

# Copy only what's needed for the viz server
COPY pyproject.toml uv.lock README.md ./
COPY src/data/ src/data/
COPY src/schema/ src/schema/
COPY viz/ viz/
COPY build_graph.py .

# Install dependencies
RUN pip install --no-cache-dir -e .

EXPOSE 4173

# Bind to 0.0.0.0 instead of 127.0.0.1 for Docker
CMD ["python", "viz/server.py", "--port", "4173"]
