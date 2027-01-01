"""One-time import of an explicitly selected Hermes profile. Never edit the source."""

from __future__ import annotations

import argparse
import os
import stat
from pathlib import Path
from urllib.parse import urlsplit

from requests import RequestException
from styx.storage.cognition import redact_journal_text

from styx_hermes.client import StyxCoreClient

_FILES = {"SOUL.md": "SOUL.md", "USER.md": "memories/USER.md", "MEMORY.md": "memories/MEMORY.md"}


def read_profile(home: Path) -> dict[str, str]:
    if not home.is_dir() or home.is_symlink():
        raise ValueError("Укажите каталог профиля Hermes без символических ссылок.")
    result = {}
    for name, relative in _FILES.items():
        path = home / relative
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError("Символические ссылки в профиле не поддерживаются.")
        if not path.exists():
            continue
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("Ожидается обычный файл профиля.")
        with path.open(encoding="utf-8-sig") as stream:
            text = stream.read(65537)
        if len(text) > 65536 or "\x00" in text:
            raise ValueError("Файл должен содержать до 65 536 символов UTF-8 без NUL.")
        if text.strip():
            result[name] = redact_journal_text(text.strip(), limit=65536)
    if not result:
        raise ValueError("В профиле нет непустых SOUL.md, memories/USER.md или memories/MEMORY.md.")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Перенос исходного профиля Hermes в память одного агента Styx."
    )
    parser.add_argument("--hermes-home", type=Path, required=True)
    parser.add_argument("--agent-id", required=True)
    parser.add_argument(
        "--daemon-url", help="Адрес локального daemon или HTTPS. По умолчанию STYX_DAEMON_URL."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Отправить снимок файлов. Без этого флага работает только локальная проверка.",
    )
    args = parser.parse_args(argv)
    addr = args.daemon_url or os.environ.get("STYX_DAEMON_URL") or "http://127.0.0.1:8788"
    try:
        url = urlsplit(addr)
        if (
            not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or not (
                url.scheme == "https"
                or (url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"})
            )
        ):
            parser.error("Укажите HTTPS или локальный HTTP-адрес без учётных данных и параметров.")
        if not args.agent_id.strip():
            parser.error("Нужен идентификатор агента.")
        files = read_profile(args.hermes_home.expanduser())
    except (OSError, ValueError):
        parser.error("Проверьте путь, тип, размер и кодировку файлов профиля и адрес daemon.")
    print(f"{args.agent_id} → {addr}")
    for name, content in files.items():
        print(f"{name} — {len(content)} символов")
    if not args.apply:
        print("Локальная проверка. Перед --apply проверьте содержимое на наличие секретов.")
        return 0
    client = StyxCoreClient(base_url=addr, token=os.environ.get("STYX_HTTP_TOKEN", ""), social_token="")
    try:
        client.initialize_agent(args.agent_id)
        results = client.import_profile(args.agent_id, files)
        for name in files:
            print(f"{name} — {results[name]}")
    except (RequestException, KeyError, ValueError) as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        parser.error(
            f"Сбой импорта ({code or 'daemon'}). Проверьте соединение и наличие ранее загруженного снимка."
        )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
