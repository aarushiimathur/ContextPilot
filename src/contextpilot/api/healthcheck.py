from http.client import HTTPConnection

from contextpilot.api.config import Settings


def main():
    settings = Settings()
    connection = HTTPConnection("127.0.0.1", settings.port, timeout=4)
    try:
        connection.request("GET", "/health", headers={"Host": settings.allowed_hosts[0]})
        return 0 if connection.getresponse().status == 200 else 1
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
