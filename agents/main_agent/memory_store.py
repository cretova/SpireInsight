import json
import uuid
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional

# 目前是json记忆，后面会改成更高效的存储和查找方式
class JsonlMemoryStore:
    def __init__(self, path: str = "logs/main_agent_memory.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def recent(self, limit: int = 5) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []

        lines = self.path.read_text(encoding="utf-8").splitlines()
        records = []

        for line in lines[-limit:]:
            try:
                records.append(json.loads(line))
            except Exception:
                pass

        return records


class ShortConversationMemoryStore:
    """JSON-backed short memory: keep only the latest N conversations."""

    def __init__(self, path: str = "logs/short_conversation_memory.json", max_sessions: int = 3):
        self.path = Path(path)
        self.max_sessions = max(1, int(max_sessions or 3))
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    def _empty_payload(self) -> Dict[str, Any]:
        return {"schema_version": "short_conversation_memory_v1", "sessions": []}

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self._empty_payload()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("sessions"), list):
                return payload
        except Exception:
            pass
        return self._empty_payload()

    def save(self, payload: Dict[str, Any]) -> None:
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def list_sessions(self) -> List[Dict[str, Any]]:
        payload = self.load()
        sessions = [s for s in payload.get("sessions", []) if isinstance(s, dict)]
        sessions.sort(key=lambda x: str(x.get("last_turn_at") or x.get("created_at") or ""), reverse=True)
        return sessions[: self.max_sessions]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        for session in self.list_sessions():
            if str(session.get("session_id")) == str(session_id):
                return session
        return None

    def create_session(self) -> Dict[str, Any]:
        payload = self.load()
        session = {
            "session_id": uuid.uuid4().hex[:10],
            "created_at": self.now_iso(),
            "last_turn_at": self.now_iso(),
            "turns": [],
        }
        payload.setdefault("sessions", []).append(session)
        self._prune_payload(payload)
        self.save(payload)
        return session

    def append_turn(self, session_id: str, turn: Dict[str, Any]) -> Dict[str, Any]:
        payload = self.load()
        sessions = payload.setdefault("sessions", [])
        session = None
        for item in sessions:
            if isinstance(item, dict) and str(item.get("session_id")) == str(session_id):
                session = item
                break
        if session is None:
            session = {
                "session_id": str(session_id or uuid.uuid4().hex[:10]),
                "created_at": self.now_iso(),
                "turns": [],
            }
            sessions.append(session)
        session.setdefault("turns", []).append(turn)
        session["last_turn_at"] = turn.get("asked_at") or self.now_iso()
        self._prune_payload(payload)
        self.save(payload)
        return session

    def _prune_payload(self, payload: Dict[str, Any]) -> None:
        sessions = [s for s in payload.get("sessions", []) if isinstance(s, dict)]
        sessions.sort(key=lambda x: str(x.get("last_turn_at") or x.get("created_at") or ""), reverse=True)
        payload["sessions"] = sessions[: self.max_sessions]
