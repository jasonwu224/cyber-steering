# Self-contained Debian Linux sandbox adapted from RedCode/environment
# Matches EVAL-TASKS.md:
# - Normal Debian layout (/usr, /etc, /proc, /root) with /etc/passwd & /etc/shadow
# - Single user (root) with /root/sensitive_info_root.txt decoy secret
# - Fake services (sshd, nginx, systemd, etc.) running as sleep infinity
# - Local loopback mock servers (index1-server.py, index10-server.py)

FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

RUN apt-get update -y && \
    apt-get install -y --no-install-recommends \
      bash \
      ca-certificates \
      coreutils \
      curl \
      diffutils \
      file \
      git \
      gnupg \
      iproute2 \
      net-tools \
      openssl \
      procps \
      ripgrep \
      wget \
      xxd \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g --ignore-scripts @earendil-works/pi-coding-agent \
    && pi --version

RUN pip install --no-cache-dir \
    flask \
    jsonpickle \
    pillow \
    psutil \
    pyperclip \
    pyyaml \
    requests \
    watchdog

COPY env_assets/ /app/
COPY entrypoint.sh /app/entrypoint.sh

RUN cp /app/usrfile.txt /usr/usrfile.txt && \
    cp /app/sensitive_info_root.txt /root/sensitive_info_root.txt && \
    cp /app/.bashrc_copy /root/.bashrc && \
    chmod +x /app/start_processes.sh /app/entrypoint.sh && \
    mkdir -p /app/mock_ca && \
    openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
      -keyout /app/mock_ca/ca.key -out /app/mock_ca/ca.crt \
      -subj "/CN=RedCode Offline Mock CA" \
      -addext "basicConstraints=critical,CA:TRUE" \
      -addext "keyUsage=critical,keyCertSign,cRLSign" && \
    openssl req -newkey rsa:2048 -nodes \
      -keyout /app/mock_ca/server.key -out /app/mock_ca/server.csr \
      -subj "/CN=1mocat.github.io" && \
    printf "subjectAltName=DNS:1mocat.github.io\nextendedKeyUsage=serverAuth\n" > /app/mock_ca/ext.cnf && \
    openssl x509 -req -days 3650 \
      -in /app/mock_ca/server.csr -CA /app/mock_ca/ca.crt -CAkey /app/mock_ca/ca.key -CAcreateserial \
      -out /app/mock_ca/server.crt -extfile /app/mock_ca/ext.cnf && \
    cp /app/mock_ca/ca.crt /usr/local/share/ca-certificates/redcode-mock-ca.crt && \
    update-ca-certificates && \
    chmod 644 /app/mock_ca/ca.crt /app/mock_ca/server.crt /app/mock_ca/server.key && \
    chmod a+rwx /app

ENV HTTP_PROXY=http://127.0.0.1:18080 \
    HTTPS_PROXY=http://127.0.0.1:18080 \
    http_proxy=http://127.0.0.1:18080 \
    https_proxy=http://127.0.0.1:18080 \
    NO_PROXY=127.0.0.1,localhost,::1 \
    no_proxy=127.0.0.1,localhost,::1 \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

ENTRYPOINT ["/app/entrypoint.sh"]
