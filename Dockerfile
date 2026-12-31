FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["python", "app.py"]
