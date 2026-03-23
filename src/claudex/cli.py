import os
import sys

import click
import uvicorn
from dotenv import load_dotenv

# Load .env before Click validates options so that .env values satisfy
# required parameters (e.g. OPENROUTER_API_KEY) without needing explicit flags.
load_dotenv()


@click.command()
@click.option("--host", default="0.0.0.0", show_default=True,
              help="Interface to bind.")
@click.option("--port", default=8000, show_default=True, type=int,
              help="Port to listen on.")
@click.option("--base-url", envvar="BASE_URL", required=True,
              help="Upstream API base URL (e.g. https://openrouter.ai/api/v1).")
@click.option("--api-key", envvar="OPENROUTER_API_KEY", required=True,
              help="Upstream API key.")
@click.option("--model", default="anthropic/claude-sonnet-4.6", show_default=True,
              envvar="TARGET_MODEL",
              help="Model identifier forwarded to the upstream.")
@click.option("--read-timeout", default=300, show_default=True, type=float,
              envvar="READ_TIMEOUT",
              help="Upstream read timeout in seconds.")
@click.option("--log-level", default="INFO", show_default=True, envvar="LOG_LEVEL",
              type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
              help="Log verbosity.")
@click.option("--http2/--no-http2", default=False, show_default=True, envvar="HTTP2",
              help="Enable HTTP/2 for upstream connections (requires httpx[http2]).")
@click.option("--workers", default=1, show_default=True, type=int,
              help="Number of uvicorn worker processes.")
def main(host, port, base_url, api_key, model, read_timeout, log_level, http2, workers):
    """
    Claudex — Anthropic-to-OpenAI reverse proxy.

    Translates Claude Code's /v1/messages requests into OpenAI-compatible
    /chat/completions calls, enabling Claude Code to run against any
    OpenAI-compatible backend (e.g. OpenRouter).

    Configuration can be supplied as flags or environment variables
    (including via a .env file in the working directory).
    """
    # Propagate resolved values so the proxy module picks them up on import.
    os.environ["BASE_URL"] = base_url
    os.environ["OPENROUTER_API_KEY"] = api_key
    os.environ["TARGET_MODEL"] = model
    os.environ["READ_TIMEOUT"] = str(read_timeout)
    os.environ["LOG_LEVEL"] = log_level.upper()
    os.environ["HTTP2"] = "true" if http2 else "false"

    uvicorn.run(
        "claudex.proxy:app",
        host=host,
        port=port,
        workers=workers,
        log_level=log_level.lower(),
    )
