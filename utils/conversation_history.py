import json
import os
from datetime import datetime, timezone
from uuid import uuid4

from utils.path_tool import get_abs_path


def get_history_root() -> str:
    return get_abs_path("conversation_history")


def ensure_history_root() -> str:
    history_root = get_history_root()
    os.makedirs(history_root, exist_ok=True)
    return history_root


def create_session_id() -> str:
    return uuid4().hex


def get_session_file_path(session_id: str) -> str:
    return os.path.join(ensure_history_root(), f"{session_id}.json")


def load_session_history(session_id: str) -> list[dict]:
    file_path = get_session_file_path(session_id)
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        return []

    return messages


def save_session_history(session_id: str, messages: list[dict]) -> None:
    payload = {
        "session_id": session_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "messages": messages,
    }

    file_path = get_session_file_path(session_id)
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
