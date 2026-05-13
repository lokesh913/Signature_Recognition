FROM google/cloud-sdk:latest

WORKDIR /sign

RUN apt-get update -y && \
    apt-get install -y \
        python3 \
        python3-venv \
        python3-pip \
        apt-transport-https \
        ca-certificates \
        gnupg \
        ffmpeg \
        libsm6 \
        libxext6 && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH"
ENV APP_HOST=0.0.0.0
ENV APP_PORT=8000
ENV AUTO_OPEN_BROWSER=false

COPY requirements.txt /sign/requirements.txt
COPY setup.py /sign/setup.py
COPY src /sign/src

RUN pip install --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY . /sign

EXPOSE 8000

CMD ["python", "main.py"]