FROM python:3.13-slim

WORKDIR /app

# Assuming this branch only has viz/ and the minimal dependencies
COPY . .

# Install minimal dependencies (adjust as needed)
RUN pip install --no-cache-dir flask  # or whatever viz/server.py needs

EXPOSE 4173

CMD ["python", "server.py", "--port", "4173"]
