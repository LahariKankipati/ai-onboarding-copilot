FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Expose port
EXPOSE 8001

# Run the API server
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8001"]
