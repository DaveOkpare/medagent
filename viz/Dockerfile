FROM python:3.13-slim

WORKDIR /app

# server.py is stdlib-only (http.server); no third-party dependencies.
ENV PYTHONUNBUFFERED=1

COPY . .

EXPOSE 4173

CMD ["python", "server.py", "--port", "4173"]
