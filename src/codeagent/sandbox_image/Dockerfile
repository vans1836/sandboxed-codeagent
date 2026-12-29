# Sandbox image the agent's code runs in.
# Hardening happens at `docker run` time (see codeagent/sandbox.py): no network,
# read-only root filesystem, dropped capabilities, CPU/memory/PID limits.
FROM python:3.12-slim

# Libraries the agent may need. Installed at build time because the sandbox has no network.
RUN pip install --no-cache-dir "pytest==8.*" "hypothesis==6.*" \
    requests beautifulsoup4 lxml pandas numpy matplotlib flask fastapi httpx

# Unprivileged user. The agent never runs as root.
RUN useradd --create-home --uid 1000 agent

# Root-owned and on the read-only root filesystem, so the agent cannot modify it.
COPY helper.py /opt/sandbox/helper.py
RUN chmod 0755 /opt/sandbox/helper.py

ENV HOME=/tmp \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace
USER agent
CMD ["sleep", "infinity"]
