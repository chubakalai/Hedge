# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    HTTP_PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# sp.py is no longer used by hedge.py.
COPY --chmod=644 hedge.py ladder2.py ht.py ./

EXPOSE 8000

# Runs as root on purpose: a Fly volume is mounted root-owned at runtime, so a
# non-root user could not write /data/hedge.json. The old CMD also served /data
# over plain HTTP, which would have exposed the state file; hedge.py now serves
# its own password-protected panel.
CMD ["python", "hedge.py", "--hyperliquid"]
