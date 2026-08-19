FROM python:3.13-slim

WORKDIR /app

# Copy only what's needed for the viz server
COPY pyproject.toml uv.lock README.md ./
COPY src/data/ src/data/
COPY viz/ viz/
COPY build_graph.py .

# Install dependencies using uv (or pip)
RUN pip install -e .

EXPOSE 4173

CMD ["python", "viz/server.py", "--port", "4173"]
