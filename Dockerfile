# Imagine de bază Python, mică și curată
FROM python:3.11-slim

# Instalăm ffmpeg (pentru conversia audio)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Directorul de lucru în container
WORKDIR /app

# Copiem fișierele de dependințe
COPY requirements.txt .

# Instalăm bibliotecile Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiem codul botului
COPY fart_bot_loudness.py .

# Setăm o variabilă care face outputul instant (fără delay în logs)
ENV PYTHONUNBUFFERED=1

# Comanda care rulează botul
CMD ["python", "fart_bot_loudness.py"]
