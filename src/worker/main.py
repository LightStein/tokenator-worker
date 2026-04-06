"""Entry point for the Tokenator Worker Node.

Usage:
    python -m worker --coordinator https://tokenator.deltaops.net --auth-token <token>
    python -m worker --mock-inference  # Development mode without GPU/model

Or via the installed CLI:
    tokenator-worker --coordinator https://tokenator.deltaops.net --auth-token <token>
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import click
import structlog


def _configure_logging(level: str) -> None:
    """Configure structlog with human-readable console output."""
    import logging

    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    numeric_level = level_map.get(level.upper(), logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty()),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


@click.command("tokenator-worker")
@click.option(
    "--coordinator",
    "coordinator_url",
    default="https://tokenator.deltaops.net",
    envvar="TOKENATOR_COORDINATOR_URL",
    help="Coordinator gRPC endpoint URL.",
    show_default=True,
)
@click.option(
    "--auth-token",
    "auth_token",
    default="",
    envvar="TOKENATOR_AUTH_TOKEN",
    help="Authentication token for Coordinator registration.",
)
@click.option(
    "--data-dir",
    "data_dir",
    default=None,
    type=click.Path(path_type=Path),
    envvar="TOKENATOR_DATA_DIR",
    help="Root directory for cached shards and state. Default: ~/.tokenator",
)
@click.option(
    "--gpu-index",
    default=0,
    envvar="TOKENATOR_GPU_INDEX",
    help="CUDA device index to use.",
    show_default=True,
)
@click.option(
    "--mock-inference",
    is_flag=True,
    default=False,
    envvar="TOKENATOR_MOCK_INFERENCE",
    help="Use mock inference engine (no GPU or model weights needed).",
)
@click.option(
    "--max-cache-gb",
    default=80.0,
    envvar="TOKENATOR_MAX_CACHE_GB",
    help="Maximum disk cache for shard files (GB).",
    show_default=True,
)
@click.option(
    "--max-sessions",
    "max_concurrent_sessions",
    default=4,
    envvar="TOKENATOR_MAX_CONCURRENT_SESSIONS",
    help="Maximum concurrent inference sessions.",
    show_default=True,
)
@click.option(
    "--port",
    "grpc_listen_port",
    default=9473,
    envvar="TOKENATOR_GRPC_LISTEN_PORT",
    help="Port for the inference pipeline gRPC server.",
    show_default=True,
)
@click.option(
    "--log-level",
    default="INFO",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    envvar="TOKENATOR_LOG_LEVEL",
    help="Log level.",
    show_default=True,
)
@click.version_option(package_name="tokenator-worker")
def main(
    coordinator_url: str,
    auth_token: str,
    data_dir: Path | None,
    gpu_index: int,
    mock_inference: bool,
    max_cache_gb: float,
    max_concurrent_sessions: int,
    grpc_listen_port: int,
    log_level: str,
) -> None:
    """Tokenator Worker Node -- distributed LLM inference agent.

    Registers with the Coordinator, downloads model shards, loads transformer
    layers into GPU VRAM, and serves inference as part of a distributed pipeline.
    """
    _configure_logging(log_level)
    logger = structlog.get_logger("worker.main")

    from worker import __version__

    logger.info("tokenator_worker", version=__version__, pid=__import__("os").getpid())

    # Build config
    from worker.config import WorkerConfig

    overrides: dict = {
        "coordinator_url": coordinator_url,
        "auth_token": auth_token,
        "gpu_index": gpu_index,
        "mock_inference": mock_inference,
        "max_cache_gb": max_cache_gb,
        "max_concurrent_sessions": max_concurrent_sessions,
        "grpc_listen_port": grpc_listen_port,
        "log_level": log_level.upper(),
    }
    if data_dir is not None:
        overrides["data_dir"] = data_dir

    config = WorkerConfig(**overrides)

    # Validate
    if not config.auth_token and not config.mock_inference:
        logger.error("auth_token_required")
        click.echo("Error: --auth-token is required (or use --mock-inference for dev mode).", err=True)
        sys.exit(1)

    # Print startup info
    logger.info(
        "config",
        coordinator=config.coordinator_url,
        data_dir=str(config.data_dir),
        gpu_index=config.gpu_index,
        mock=config.mock_inference,
        max_cache_gb=config.max_cache_gb,
        max_sessions=config.max_concurrent_sessions,
        port=config.grpc_listen_port,
    )

    # Run the agent
    from worker.agent import WorkerAgent

    agent = WorkerAgent(config)

    try:
        asyncio.run(agent.run())
    except KeyboardInterrupt:
        logger.info("keyboard_interrupt")
    except Exception:
        logger.error("fatal_error", exc_info=True)
        sys.exit(1)

    logger.info("exited")


if __name__ == "__main__":
    main()
