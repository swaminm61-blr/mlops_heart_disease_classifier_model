FROM python:3.12-slim
WORKDIR /app
RUN mkdir -p /app/model/artifacts
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY run_all.py .
EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "120", "run_all:flask_app"]
