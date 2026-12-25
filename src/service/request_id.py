from __future__ import annotations

import logging
import re
import uuid
from contextvars import ContextVar

HEADER = "X-Request-ID"
VALID = re.compile(r"[\w.:-]{1,128}")
current: ContextVar[str] = ContextVar("request_id", default="-")


def pick(incoming: str | None) -> str:
    return incoming if incoming and VALID.fullmatch(incoming) else str(uuid.uuid4())


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = current.get()
        return True


def install() -> None:
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-8s %(name)s [%(request_id)s] | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for handler in logging.getLogger().handlers:
        handler.addFilter(RequestIdFilter())
        handler.setFormatter(formatter)
