FROM docker.io/library/python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app
COPY server.py /app/server.py
COPY static/ /app/static/

EXPOSE 8080
USER 65532:65532

CMD ["python3", "/app/server.py"]
