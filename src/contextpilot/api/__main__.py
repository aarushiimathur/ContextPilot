import logging

import uvicorn

from contextpilot.api.config import Settings


def main():
    settings = Settings()
    logging.basicConfig(level=settings.log_level, format="%(message)s")
    uvicorn.run("contextpilot.api.app:app", host=settings.host, port=settings.port,
                log_level=settings.log_level.lower(), access_log=False,
                forwarded_allow_ips=settings.forwarded_allow_ips,
                limit_concurrency=32 if settings.public_mode else None)


if __name__ == "__main__":
    main()
