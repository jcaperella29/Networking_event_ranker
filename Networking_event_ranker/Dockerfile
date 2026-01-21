FROM python:3.11-slim

# Prevents Python from writing .pyc files and buffers
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# System deps (minimal). sklearn wheels generally work without build tools on slim,
# but this keeps you safe if something needs compilation.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your app code
COPY . .

# Dash default port
EXPOSE 8050

# Production server
# IMPORTANT: "app:server" assumes app.py defines "server = app.server"
CMD ["gunicorn", "-b", "0.0.0.0:8050", "app:server", "--workers", "2", "--threads", "4", "--timeout", "120"]
