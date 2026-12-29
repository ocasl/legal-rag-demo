FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
# 可选：-e LLM_BASE_URL=... -e LLM_API_KEY=... -e LLM_MODEL=...；不传则用抽取式回答
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
