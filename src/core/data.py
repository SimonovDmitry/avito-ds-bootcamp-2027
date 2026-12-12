import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable, Iterator

from src.core.domain import Dialogue, Message


@dataclass(frozen=True)
class Example:
    dialogue: Dialogue
    target: str | None


class DatasetError(ValueError):
    pass


def _read_messages(payload: str) -> tuple[Message, ...]:
    try:
        messages = json.loads(payload)
    except json.JSONDecodeError as error:
        raise DatasetError(f"невалидный JSON в payload ({error.msg})") from error

    if not isinstance(messages, list):
        raise DatasetError("payload должен содержать список сообщений")

    parsed = []
    for index, message in enumerate(messages, start=1):
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("side"), bool)
            or not isinstance(message.get("text"), str)
        ):
            raise DatasetError(f"сообщение {index} должно содержать side (bool) и text (str)")
        parsed.append(Message(text=message["text"], is_seller=message["side"]))
    return tuple(parsed)


def read_examples(path: Path, *, require_target: bool = False) -> Iterator[Example]:
    required = {"chat_id", "vertical", "payload"}
    if require_target:
        required.add("target")

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise DatasetError(f"{path}: отсутствуют столбцы {', '.join(sorted(missing))}")

        for row in reader:
            try:
                if None in row or not all(row.get(column) for column in required):
                    raise DatasetError("неверное количество полей или пустое обязательное поле")
                dialogue = Dialogue(
                    chat_id=row["chat_id"],
                    vertical=row["vertical"],
                    messages=_read_messages(row["payload"]),
                )
                yield Example(dialogue=dialogue, target=row.get("target"))
            except DatasetError as error:
                raise DatasetError(f"{path}, строка {reader.line_num}: {error}") from error


def write_predictions(path: Path, rows: Iterable[tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    count = 0
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temp_path = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("chat_id", "target_price"))
            for row in rows:
                writer.writerow(row)
                count += 1
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return count
