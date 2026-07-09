FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5005

CMD ["gunicorn", "api_web_seg:app", "--bind", "0.0.0.0:5005"]