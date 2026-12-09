from __future__ import annotations

import base64
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except ImportError:  # history and profile listing remain available without the optional crypto package
    AESGCM = None

from app.config import PROJECT_ROOT


class BiometricStore:
    """SQLite profile/history store with authenticated encryption for speaker embeddings."""

    KEY_ENV = "VOXGUARD_EMBEDDING_KEY"
    DB_ENV = "VOXGUARD_BIOMETRIC_DB"
    KEY_VERSION = "aesgcm-v1"

    def __init__(self, db_path: str | Path | None = None, encryption_key: bytes | None = None) -> None:
        configured_path = db_path or os.environ.get(self.DB_ENV)
        self.db_path = Path(configured_path) if configured_path else PROJECT_ROOT / "data" / "voxguard_biometrics.sqlite3"
        if encryption_key is None:
            try:
                encryption_key = self._key_from_environment()
            except RuntimeError:
                encryption_key = None
        self._key = encryption_key
        if self._key is not None and len(self._key) != 32:
            raise ValueError("The embedding encryption key must be exactly 32 bytes for AES-256-GCM.")
        self._cipher = AESGCM(self._key) if self._key is not None and AESGCM is not None else None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @classmethod
    def _key_from_environment(cls) -> bytes:
        encoded = os.environ.get(cls.KEY_ENV)
        if not encoded:
            raise RuntimeError(f"Set {cls.KEY_ENV} to a URL-safe base64 encoded 32-byte key before using biometric storage.")
        try:
            key = base64.urlsafe_b64decode(encoded.encode("ascii"))
        except Exception as exc:
            raise ValueError(f"{cls.KEY_ENV} is not valid URL-safe base64.") from exc
        if len(key) != 32:
            raise ValueError(f"{cls.KEY_ENV} must decode to exactly 32 bytes.")
        return key

    @staticmethod
    def generate_key() -> str:
        """Return a key for an administrator to store outside the database and source tree."""
        if AESGCM is None:
            raise RuntimeError("Install cryptography to generate an embedding-encryption key.")
        return base64.urlsafe_b64encode(AESGCM.generate_key(bit_length=256)).decode("ascii")

    def encryption_ready(self) -> bool:
        return self._cipher is not None

    def encryption_issue(self) -> str | None:
        if AESGCM is None:
            return "cryptography is not installed in this Python environment."
        if self._cipher is None:
            return f"{self.KEY_ENV} was not available when Streamlit started."
        return None

    def _require_cipher(self):
        if self._cipher is None:
            if AESGCM is None:
                raise RuntimeError("Install cryptography before registering speaker embeddings.")
            raise RuntimeError(f"Set {self.KEY_ENV} before registering or verifying speakers.")
        return self._cipher

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS speaker_profiles (
                    profile_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    sample_count INTEGER NOT NULL CHECK (sample_count > 0)
                );
                CREATE TABLE IF NOT EXISTS speaker_embeddings (
                    embedding_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL REFERENCES speaker_profiles(profile_id) ON DELETE CASCADE,
                    nonce BLOB NOT NULL,
                    ciphertext BLOB NOT NULL,
                    dimension INTEGER NOT NULL CHECK (dimension > 0),
                    key_version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_embeddings_profile ON speaker_embeddings(profile_id);
                CREATE TABLE IF NOT EXISTS analysis_history (
                    record_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    profile_id TEXT REFERENCES speaker_profiles(profile_id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    analysis_type TEXT NOT NULL,
                    spoof_verdict TEXT NOT NULL,
                    confidence REAL,
                    p_fake REAL,
                    duration_sec REAL,
                    processing_sec REAL,
                    model_scores_json TEXT NOT NULL,
                    identity_outcome TEXT,
                    similarity_score REAL,
                    identity_score_type TEXT,
                    security_decision TEXT,
                    decision_summary TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_history_created ON analysis_history(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_history_profile ON analysis_history(profile_id);
                """
            )

    def create_profile(self, display_name: str, embeddings: Iterable[np.ndarray], model_id: str) -> dict:
        cipher = self._require_cipher()
        name = " ".join(str(display_name).split())
        if not name:
            raise ValueError("A profile name is required.")
        vectors = [self._normalize_vector(value) for value in embeddings]
        if len(vectors) < 2:
            raise ValueError("At least two valid voice samples are required to register a profile.")
        profile_id = f"spk_{uuid.uuid4().hex}"
        created_at = datetime.now(timezone.utc).isoformat()
        with self._session() as connection:
            connection.execute(
                "INSERT INTO speaker_profiles(profile_id, display_name, created_at, model_id, sample_count) VALUES (?, ?, ?, ?, ?)",
                (profile_id, name, created_at, model_id, len(vectors)),
            )
            for vector in vectors:
                embedding_id = uuid.uuid4().hex
                nonce = os.urandom(12)
                associated_data = f"{profile_id}:{embedding_id}:{self.KEY_VERSION}".encode("utf-8")
                plaintext = vector.astype("<f4", copy=False).tobytes()
                ciphertext = cipher.encrypt(nonce, plaintext, associated_data)
                connection.execute(
                    "INSERT INTO speaker_embeddings(embedding_id, profile_id, nonce, ciphertext, dimension, key_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (embedding_id, profile_id, nonce, ciphertext, int(vector.size), self.KEY_VERSION, created_at),
                )
        return {"profile_id": profile_id, "display_name": name, "created_at": created_at, "model_id": model_id, "sample_count": len(vectors)}

    @staticmethod
    def _normalize_vector(value: np.ndarray) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("An embedding is empty or contains invalid values.")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValueError("An embedding has zero magnitude.")
        return vector / norm

    def list_profiles(self) -> list[dict]:
        with self._session() as connection:
            rows = connection.execute(
                "SELECT profile_id, display_name, created_at, model_id, sample_count FROM speaker_profiles ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_profile(self, profile_id: str) -> dict | None:
        with self._session() as connection:
            row = connection.execute(
                "SELECT profile_id, display_name, created_at, model_id, sample_count FROM speaker_profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_embeddings(self, profile_id: str) -> list[np.ndarray]:
        cipher = self._require_cipher()
        with self._session() as connection:
            rows = connection.execute(
                "SELECT embedding_id, nonce, ciphertext, dimension, key_version FROM speaker_embeddings WHERE profile_id = ? ORDER BY created_at",
                (profile_id,),
            ).fetchall()
        vectors = []
        for row in rows:
            associated_data = f"{profile_id}:{row['embedding_id']}:{row['key_version']}".encode("utf-8")
            plaintext = cipher.decrypt(row["nonce"], row["ciphertext"], associated_data)
            vector = np.frombuffer(plaintext, dtype="<f4").copy()
            if vector.size != row["dimension"]:
                raise ValueError("Stored embedding dimension does not match its encrypted payload.")
            vectors.append(vector)
        return vectors

    def delete_profile(self, profile_id: str) -> bool:
        with self._session() as connection:
            cursor = connection.execute("DELETE FROM speaker_profiles WHERE profile_id = ?", (profile_id,))
        return cursor.rowcount > 0

    def add_history(self, entry: dict) -> dict:
        scores = entry.get("scores")
        scores_json = json.dumps(scores if isinstance(scores, dict) else {}, separators=(",", ":"))
        record = {
            "record_id": f"evt_{uuid.uuid4().hex}",
            "created_at": str(entry.get("time") or datetime.now(timezone.utc).isoformat()),
            "profile_id": entry.get("profile_id"),
            "filename": str(entry.get("filename") or "audio recording"),
            "analysis_type": str(entry.get("analysis_type") or "AI_SPOOF_ONLY"),
            "spoof_verdict": str(entry.get("prediction") or entry.get("spoof_verdict") or "UNCERTAIN").upper(),
            "confidence": entry.get("confidence"),
            "p_fake": entry.get("p_fake"),
            "duration_sec": entry.get("duration_sec"),
            "processing_sec": entry.get("processing_sec"),
            "model_scores_json": scores_json,
            "identity_outcome": entry.get("identity_outcome"),
            "similarity_score": entry.get("similarity_score"),
            "identity_score_type": entry.get("identity_score_type"),
            "security_decision": entry.get("security_decision"),
            "decision_summary": entry.get("decision_summary"),
        }
        with self._session() as connection:
            connection.execute(
                """INSERT INTO analysis_history(
                    record_id, created_at, profile_id, filename, analysis_type, spoof_verdict,
                    confidence, p_fake, duration_sec, processing_sec, model_scores_json,
                    identity_outcome, similarity_score, identity_score_type, security_decision, decision_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                tuple(record[key] for key in (
                    "record_id", "created_at", "profile_id", "filename", "analysis_type", "spoof_verdict",
                    "confidence", "p_fake", "duration_sec", "processing_sec", "model_scores_json",
                    "identity_outcome", "similarity_score", "identity_score_type", "security_decision", "decision_summary",
                )),
            )
        saved_scores = json.loads(record.pop("model_scores_json"))
        return {**record, "scores": saved_scores}

    def list_history(self, limit: int = 500) -> list[dict]:
        with self._session() as connection:
            rows = connection.execute(
                "SELECT * FROM analysis_history ORDER BY created_at DESC LIMIT ?", (max(1, min(int(limit), 5000)),)
            ).fetchall()
        records = []
        for row in rows:
            item = dict(row)
            item["scores"] = json.loads(item.pop("model_scores_json"))
            records.append(item)
        return records

    def clear_history(self) -> None:
        with self._session() as connection:
            connection.execute("DELETE FROM analysis_history")

    def encrypted_payloads(self, profile_id: str) -> list[bytes]:
        """Return ciphertext for diagnostics; never returns decrypted biometric data."""
        with self._session() as connection:
            rows = connection.execute("SELECT ciphertext FROM speaker_embeddings WHERE profile_id = ?", (profile_id,)).fetchall()
        return [bytes(row["ciphertext"]) for row in rows]



