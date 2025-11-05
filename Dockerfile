FROM python:3.11-slim

WORKDIR /app

# Install system deps required for some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
	build-essential \
	&& rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire project so the app can access data/ and outputs/
COPY . /app

# Flask UI runs on port 5001 (src/web/linear_ui.py)
ENV FLASK_APP=src.web.linear_ui
ENV FLASK_RUN_HOST=0.0.0.0
ENV FLASK_RUN_PORT=5001

EXPOSE 5001

# Default command: run Flask app
CMD ["flask", "run", "--host=0.0.0.0", "--port=5001"]
