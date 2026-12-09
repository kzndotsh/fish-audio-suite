FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock .python-version README.md LICENSE ./
# The dependencies first, from the lock and the members' pyproject.toml alone, so a change
# to the code reuses this layer and only the project install below runs again.
COPY packages/kit/pyproject.toml packages/kit/
COPY packages/proxy/pyproject.toml packages/proxy/
COPY packages/voice/pyproject.toml packages/voice/
RUN uv sync --frozen --no-dev --no-install-workspace --package fish-audio-suite-proxy
COPY packages packages
RUN uv sync --frozen --no-dev --no-editable --package fish-audio-suite-proxy \
    && useradd --system --no-create-home --uid 10001 fish
# Debian's security fixes, which reach apt before the next python base image. This runs
# after the dependency layer, so CI can refresh it (APT_REFRESH, the build date) on each build and
# still reuse the cached install above.
ARG APT_REFRESH=unset
RUN echo "apt refresh: $APT_REFRESH" \
    && apt-get update \
    && apt-get upgrade --yes --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*
# The proxy listens on every interface inside the container so a published
# port can reach it. It has no client auth unless FISH_PROXY_API_KEYS is set.
# Publish on loopback (-p 127.0.0.1:8849:8849) or set FISH_PROXY_API_KEYS
# before publishing on another address.
# On stop the proxy lets in-flight replies finish for up to
# FISH_PROXY_GRACEFUL_SHUTDOWN seconds (default 120). Docker kills a container
# after 10 seconds unless told otherwise, so run it with --stop-timeout 130
# (compose: stop_grace_period: 130s), which is that drain plus 10 seconds.
ENV PATH="/app/.venv/bin:$PATH" \
    FISH_PROXY_HOST=0.0.0.0 \
    FISH_PROXY_PORT=8849
USER fish
EXPOSE 8849
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; from fish_audio_suite_kit import env_int; p = env_int('FISH_PROXY_PORT', 8849); urllib.request.urlopen(f'http://127.0.0.1:{p if 1 <= p <= 65535 else 8849}/health', timeout=4)"]
CMD ["fish-audio-suite-proxy"]
