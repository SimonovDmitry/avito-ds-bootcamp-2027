import faulthandler
import logging
import os
import time
from contextlib import contextmanager
from typing import Iterator


logger = logging.getLogger(__name__)


@contextmanager
def startup_step(name: str) -> Iterator[None]:
    raw_timeout = os.environ.get("RUBERT_STARTUP_TIMEOUT", "0")
    try:
        timeout = int(raw_timeout)
    except ValueError as error:
        raise ValueError("RUBERT_STARTUP_TIMEOUT задаётся целым числом секунд") from error
    if timeout < 0:
        raise ValueError("RUBERT_STARTUP_TIMEOUT должен быть неотрицательным")

    started = time.monotonic()
    if timeout:
        logger.info("%s (лимит %d с)", name, timeout)
        faulthandler.dump_traceback_later(timeout, exit=True)
    else:
        logger.info("%s", name)
    try:
        yield
    finally:
        if timeout:
            faulthandler.cancel_dump_traceback_later()
    logger.info("%s завершено за %.1f с", name, time.monotonic() - started)
