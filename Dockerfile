# The web version of the check: gcloud run deploy test-the-test --source .
FROM python:3.12-slim
WORKDIR /app
COPY cloud_run/requirements.txt cloud_run/
RUN pip install --no-cache-dir -r cloud_run/requirements.txt
COPY impossible.py .
COPY wrong_brain/wrong_driver.py wrong_brain/
COPY examples/*.csv examples/*.json examples/
COPY cloud_run/app.py cloud_run/a2a_agent.py cloud_run/page.html cloud_run/archivo.woff2 cloud_run/
USER nobody
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
CMD ["python", "cloud_run/app.py"]
