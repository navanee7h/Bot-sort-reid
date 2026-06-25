"""Persistent identity mapping built on BoT-SORT appearance embeddings.

BoT-SORT handles short-term association. The SQLite gallery below maps changing
temporary track IDs to a durable person ID and can later be replaced by Qdrant
or augmented with InsightFace without changing the rest of the pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
import sqlite3
from typing import Optional

import numpy as np


class IdentityResolver(ABC):
    """Interface for a future cross-visit or cross-camera identity service."""

    @abstractmethod
    def resolve(
        self,
        *,
        camera_id: str,
        track_id: int,
        frame: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
        timestamp_seconds: float,
        embedding: np.ndarray | None = None,
        body_embedding: np.ndarray | None = None,
        face_embedding: np.ndarray | None = None,
        face_quality: float = 0.0,
        face_gender: str | None = None,
        face_age: int | None = None,
    ) -> Optional[str]:
        """Return a permanent person ID, or None when no match is available."""

    def close(self) -> None:
        """Release persistent resources, if any."""

    def unassign_track(self, camera_id: str, track_id: int) -> None:
        """Forget a temporary track -> permanent identity assignment."""

    def forget_tracks(self, camera_id: str, track_ids: list[int]) -> None:
        """Forget several stale temporary track assignments."""
        for track_id in track_ids:
            self.unassign_track(camera_id, track_id)

    def gender_hint(self, formatted_person_id: str | None) -> str | None:
        """Return an optional demographic hint for display/CSV."""
        del formatted_person_id
        return None


class NoOpIdentityResolver(IdentityResolver):
    """POC resolver: preserves temporary BoT-SORT IDs without identification."""

    def resolve(
        self,
        *,
        camera_id: str,
        track_id: int,
        frame: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
        timestamp_seconds: float,
        embedding: np.ndarray | None = None,
        body_embedding: np.ndarray | None = None,
        face_embedding: np.ndarray | None = None,
        face_quality: float = 0.0,
        face_gender: str | None = None,
        face_age: int | None = None,
    ) -> Optional[str]:
        del camera_id, track_id, frame, bbox_xyxy, timestamp_seconds, embedding, body_embedding, face_embedding, face_quality, face_gender, face_age
        return None


class PersistentIdentityResolver(IdentityResolver):
    """Map temporary tracks to durable person IDs using an SQLite vector gallery.

    Embeddings come from BoT-SORT's existing ReID encoder, so this layer adds no
    second neural-network pass. Several observations are averaged before a
    gallery decision to reduce one-frame identity mistakes.
    """

    def __init__(
        self,
        database_path: Path,
        *,
        min_observations: int = 5,
        similarity_threshold: float = 0.78,
        face_similarity_threshold: float = 0.42,
        face_min_observations: int = 1,
        face_min_quality: float = 0.55,
        minimum_margin: float = 0.04,
        update_interval: int = 10,
        max_centroid_samples: int = 100,
        max_prototypes_per_person: int = 20,
        use_face_for_identity: bool = False,
        auto_merge_threshold: float = 0.84,
        revalidate: bool = True,
        body_revalidate_threshold: float = 0.50,
        face_revalidate_threshold: float = 0.48,
        max_mismatches: int = 2,
    ) -> None:
        if min_observations < 1:
            raise ValueError("min_observations must be at least 1")
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(database_path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS identities (
                person_id INTEGER PRIMARY KEY AUTOINCREMENT,
                embedding BLOB NOT NULL,
                dimension INTEGER NOT NULL,
                sample_count INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._ensure_identity_metadata_columns()
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS identity_embeddings (
                sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                dimension INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(person_id) REFERENCES identities(person_id)
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS face_identity_embeddings (
                sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                dimension INTEGER NOT NULL,
                quality REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(person_id) REFERENCES identities(person_id)
            )
            """
        )
        # Migrate galleries created by the earlier single-centroid version.
        self.connection.execute(
            """
            INSERT INTO identity_embeddings (person_id, embedding, dimension)
            SELECT i.person_id, i.embedding, i.dimension
            FROM identities AS i
            WHERE NOT EXISTS (
                SELECT 1 FROM identity_embeddings AS e WHERE e.person_id = i.person_id
            )
            """
        )
        self.connection.commit()
        self.min_observations = min_observations
        self.similarity_threshold = similarity_threshold
        self.face_similarity_threshold = face_similarity_threshold
        self.face_min_observations = max(1, face_min_observations)
        self.face_min_quality = face_min_quality
        self.minimum_margin = minimum_margin
        self.update_interval = max(1, update_interval)
        self.max_centroid_samples = max(1, max_centroid_samples)
        self.max_prototypes_per_person = max(1, max_prototypes_per_person)
        self.use_face_for_identity = use_face_for_identity
        self.auto_merge_threshold = auto_merge_threshold
        self.revalidate = revalidate
        self.body_revalidate_threshold = body_revalidate_threshold
        self.face_revalidate_threshold = face_revalidate_threshold
        self.max_mismatches = max(1, max_mismatches)
        self.track_to_person: dict[tuple[str, int], int] = {}
        self.person_to_track: dict[tuple[str, int], tuple[str, int]] = {}
        self.pending: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        self.pending_faces: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        self.update_counters: dict[tuple[str, int], int] = defaultdict(int)
        self.mismatch_counters: dict[tuple[str, int], int] = defaultdict(int)

    def _ensure_identity_metadata_columns(self) -> None:
        existing_columns = {
            row[1] for row in self.connection.execute("PRAGMA table_info(identities)").fetchall()
        }
        columns = {
            "male_votes": "INTEGER NOT NULL DEFAULT 0",
            "female_votes": "INTEGER NOT NULL DEFAULT 0",
            "age_sum": "INTEGER NOT NULL DEFAULT 0",
            "age_count": "INTEGER NOT NULL DEFAULT 0",
        }
        for column, definition in columns.items():
            if column not in existing_columns:
                self.connection.execute(f"ALTER TABLE identities ADD COLUMN {column} {definition}")
        self.connection.commit()

    @staticmethod
    def _normalize(embedding: np.ndarray) -> np.ndarray | None:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-12 else None

    @staticmethod
    def _format_person_id(person_id: int) -> str:
        return f"P{person_id:06d}"

    def _gallery(self, table: str, dimension: int) -> list[tuple[int, np.ndarray]]:
        if table not in {"identity_embeddings", "face_identity_embeddings"}:
            raise ValueError(f"Unexpected gallery table: {table}")
        rows = self.connection.execute(
            f"SELECT person_id, embedding FROM {table} WHERE dimension = ?",
            (dimension,),
        ).fetchall()
        return [
            (int(person_id), np.frombuffer(blob, dtype=np.float32).copy())
            for person_id, blob in rows
        ]

    def _match(self, query: np.ndarray, *, table: str, threshold: float) -> int | None:
        gallery = self._gallery(table, query.size)
        if not gallery:
            return None
        score_by_person: dict[int, float] = {}
        for person_id, prototype in gallery:
            score = float(np.dot(query, prototype))
            score_by_person[person_id] = max(score_by_person.get(person_id, -1.0), score)
        scored = sorted(
            ((score, person_id) for person_id, score in score_by_person.items()),
            reverse=True,
        )
        best_score, best_person = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else -1.0
        if best_score < threshold:
            return None
        if len(scored) > 1 and best_score - second_score < self.minimum_margin:
            # Ambiguous matches are exactly how two different people collapse
            # into one Pxxxxx ID in crowded CCTV footage. Prefer a new/unknown
            # identity over assigning the same permanent ID to the wrong human.
            return None
        return best_person

    def _release_key(self, key: tuple[str, int]) -> None:
        person_id = self.track_to_person.pop(key, None)
        if person_id is not None and self.person_to_track.get((key[0], person_id)) == key:
            self.person_to_track.pop((key[0], person_id), None)
        self.update_counters.pop(key, None)
        self.mismatch_counters.pop(key, None)
        self.pending.pop(key, None)
        self.pending_faces.pop(key, None)

    def _claim_person(self, key: tuple[str, int], person_id: int) -> bool:
        owner_key = self.person_to_track.get((key[0], person_id))
        if owner_key is not None and owner_key != key:
            # A single permanent ID should not be displayed on two active
            # tracks. This is the "multiple persons same id" failure mode.
            return False
        self.track_to_person[key] = person_id
        self.person_to_track[(key[0], person_id)] = key
        return True

    def _best_match(self, query: np.ndarray, *, table: str) -> tuple[int | None, float]:
        gallery = self._gallery(table, query.size)
        if not gallery:
            return None, -1.0
        score_by_person: dict[int, float] = {}
        for person_id, prototype in gallery:
            score = float(np.dot(query, prototype))
            score_by_person[person_id] = max(score_by_person.get(person_id, -1.0), score)
        best_person, best_score = max(score_by_person.items(), key=lambda item: item[1])
        return best_person, best_score

    def _score_person(self, person_id: int, query: np.ndarray, *, table: str) -> float | None:
        gallery = self._gallery(table, query.size)
        scores = [float(np.dot(query, prototype)) for gallery_person_id, prototype in gallery if gallery_person_id == person_id]
        return max(scores) if scores else None

    def _create(self, body_embedding: np.ndarray | None = None, face_embedding: np.ndarray | None = None, face_quality: float = 0.0) -> int:
        seed = body_embedding if body_embedding is not None else face_embedding
        if seed is None:
            raise ValueError("Cannot create an identity without at least one embedding")
        cursor = self.connection.execute(
            "INSERT INTO identities (embedding, dimension, sample_count) VALUES (?, ?, ?)",
            (seed.astype(np.float32).tobytes(), seed.size, 1),
        )
        person_id = int(cursor.lastrowid)
        if body_embedding is not None:
            self._insert_body_embedding(person_id, body_embedding, commit=False)
        if face_embedding is not None:
            self._insert_face_embedding(person_id, face_embedding, face_quality, commit=False)
        self.connection.commit()
        return person_id

    def _reuse_or_create(
        self,
        *,
        body_embedding: np.ndarray | None = None,
        face_embedding: np.ndarray | None = None,
        face_quality: float = 0.0,
    ) -> int:
        # A second, stricter pass used only before creating a brand-new person.
        # It prevents late-run split IDs such as P000001/P000033 when the same
        # person reappears with a strong gallery match but the normal margin
        # gate rejected it as ambiguous.
        if body_embedding is not None:
            best_person, best_score = self._best_match(body_embedding, table="identity_embeddings")
            if best_person is not None and best_score >= self.auto_merge_threshold:
                self._update_centroid(best_person, body_embedding)
                if face_embedding is not None:
                    self._insert_face_embedding(best_person, face_embedding, face_quality, commit=True)
                return best_person
        if face_embedding is not None and self.use_face_for_identity:
            best_person, best_score = self._best_match(face_embedding, table="face_identity_embeddings")
            if best_person is not None and best_score >= max(self.face_similarity_threshold + 0.10, 0.65):
                self._insert_face_embedding(best_person, face_embedding, face_quality, commit=True)
                return best_person
        return self._create(
            body_embedding=body_embedding,
            face_embedding=face_embedding,
            face_quality=face_quality,
        )

    def _insert_body_embedding(self, person_id: int, embedding: np.ndarray, *, commit: bool = True) -> None:
        self.connection.execute(
            "INSERT INTO identity_embeddings (person_id, embedding, dimension) VALUES (?, ?, ?)",
            (person_id, embedding.astype(np.float32).tobytes(), embedding.size),
        )
        if commit:
            self.connection.commit()

    def _insert_face_embedding(
        self,
        person_id: int,
        embedding: np.ndarray,
        quality: float,
        *,
        commit: bool = True,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO face_identity_embeddings (person_id, embedding, dimension, quality)
            VALUES (?, ?, ?, ?)
            """,
            (person_id, embedding.astype(np.float32).tobytes(), embedding.size, float(quality)),
        )
        self.connection.execute(
            """
            DELETE FROM face_identity_embeddings
            WHERE person_id = ? AND sample_id NOT IN (
                SELECT sample_id FROM face_identity_embeddings
                WHERE person_id = ? ORDER BY quality DESC, sample_id DESC LIMIT ?
            )
            """,
            (person_id, person_id, self.max_prototypes_per_person),
        )
        if commit:
            self.connection.commit()

    def _update_centroid(self, person_id: int, embedding: np.ndarray) -> None:
        row = self.connection.execute(
            "SELECT embedding, sample_count FROM identities WHERE person_id = ?",
            (person_id,),
        ).fetchone()
        if row is None:
            return
        old = np.frombuffer(row[0], dtype=np.float32).copy()
        count = min(int(row[1]), self.max_centroid_samples)
        centroid = self._normalize(old * count + embedding)
        if centroid is None:
            return
        self.connection.execute(
            """
            UPDATE identities
            SET embedding = ?, sample_count = ?, updated_at = CURRENT_TIMESTAMP
            WHERE person_id = ?
            """,
            (centroid.astype(np.float32).tobytes(), min(count + 1, self.max_centroid_samples), person_id),
        )
        self.connection.execute(
            "INSERT INTO identity_embeddings (person_id, embedding, dimension) VALUES (?, ?, ?)",
            (person_id, embedding.astype(np.float32).tobytes(), embedding.size),
        )
        self.connection.execute(
            """
            DELETE FROM identity_embeddings
            WHERE person_id = ? AND sample_id NOT IN (
                SELECT sample_id FROM identity_embeddings
                WHERE person_id = ? ORDER BY sample_id DESC LIMIT ?
            )
            """,
            (person_id, person_id, self.max_prototypes_per_person),
        )
        self.connection.commit()

    def _add_face_observation(self, person_id: int, embedding: np.ndarray, quality: float) -> None:
        self._insert_face_embedding(person_id, embedding, quality, commit=True)

    def _add_demographics(self, person_id: int, gender: str | None, age: int | None) -> None:
        updates: list[str] = []
        params: list[int] = []
        if gender == "male":
            updates.append("male_votes = male_votes + 1")
        elif gender == "female":
            updates.append("female_votes = female_votes + 1")
        if age is not None and 0 <= age <= 120:
            updates.append("age_sum = age_sum + ?")
            updates.append("age_count = age_count + 1")
            params.append(int(age))
        if not updates:
            return
        params.append(person_id)
        self.connection.execute(
            f"UPDATE identities SET {', '.join(updates)}, updated_at = CURRENT_TIMESTAMP WHERE person_id = ?",
            params,
        )
        self.connection.commit()

    def gender_hint(self, formatted_person_id: str | None) -> str | None:
        if not formatted_person_id:
            return None
        try:
            person_id = int(formatted_person_id.removeprefix("P"))
        except ValueError:
            return None
        row = self.connection.execute(
            "SELECT male_votes, female_votes FROM identities WHERE person_id = ?",
            (person_id,),
        ).fetchone()
        if row is None:
            return None
        male_votes, female_votes = int(row[0]), int(row[1])
        if male_votes == 0 and female_votes == 0:
            return None
        if male_votes == female_votes:
            return "unknown"
        return "male" if male_votes > female_votes else "female"

    def _revalidation_mismatch(
        self,
        person_id: int,
        *,
        body_vector: np.ndarray | None,
        face_vector: np.ndarray | None,
        face_quality: float,
    ) -> bool:
        if not self.revalidate:
            return False

        # Face evidence is strongest. If a clear face matches another known
        # person, or clearly does not match the current one, the track likely
        # swapped to a different human.
        if face_vector is not None and face_quality >= self.face_min_quality:
            best_face_person, best_face_score = self._best_match(face_vector, table="face_identity_embeddings")
            if (
                best_face_person is not None
                and best_face_person != person_id
                and best_face_score >= self.face_similarity_threshold
            ):
                return True
            current_face_score = self._score_person(person_id, face_vector, table="face_identity_embeddings")
            if current_face_score is not None and current_face_score < self.face_revalidate_threshold:
                return True

        if body_vector is not None:
            best_body_person, best_body_score = self._best_match(body_vector, table="identity_embeddings")
            if (
                best_body_person is not None
                and best_body_person != person_id
                # Revalidation should be stricter than first assignment. Body
                # embeddings from wide CCTV crops are noisy; otherwise one
                # stable BoT-SORT track can flip Pxxxxx IDs mid-track.
                and best_body_score >= max(self.similarity_threshold + 0.12, 0.78)
            ):
                return True
            current_body_score = self._score_person(person_id, body_vector, table="identity_embeddings")
            if current_body_score is not None and current_body_score < self.body_revalidate_threshold:
                return True

        return False

    def resolve(
        self,
        *,
        camera_id: str,
        track_id: int,
        frame: np.ndarray,
        bbox_xyxy: tuple[int, int, int, int],
        timestamp_seconds: float,
        embedding: np.ndarray | None = None,
        body_embedding: np.ndarray | None = None,
        face_embedding: np.ndarray | None = None,
        face_quality: float = 0.0,
        face_gender: str | None = None,
        face_age: int | None = None,
    ) -> Optional[str]:
        del frame, bbox_xyxy, timestamp_seconds
        key = (camera_id, track_id)
        person_id = self.track_to_person.get(key)
        # ``embedding`` is the legacy BoT-SORT body vector. ``body_embedding``
        # can be a stronger OSNet vector. Prefer the explicit body embedding
        # when present, otherwise keep backward compatibility.
        raw_body = body_embedding if body_embedding is not None else embedding
        body_vector = self._normalize(raw_body) if raw_body is not None else None
        face_vector = self._normalize(face_embedding) if face_embedding is not None else None

        if person_id is not None:
            if self._revalidation_mismatch(
                person_id,
                body_vector=body_vector,
                face_vector=face_vector,
                face_quality=face_quality,
            ):
                self.mismatch_counters[key] += 1
                if self.mismatch_counters[key] >= self.max_mismatches:
                    # BoT-SORT likely swapped this temporary track to another
                    # person. Break the stale permanent mapping and let the
                    # current observations be identified from scratch.
                    self._release_key(key)
                    person_id = None
                else:
                    return None
            else:
                self.mismatch_counters.pop(key, None)

        if person_id is not None:
            if face_vector is not None and face_quality >= self.face_min_quality:
                self._add_face_observation(person_id, face_vector, face_quality)
                self._add_demographics(person_id, face_gender, face_age)
            if body_vector is not None:
                self.update_counters[key] += 1
                if self.update_counters[key] % self.update_interval == 0:
                    self._update_centroid(person_id, body_vector)
            return self._format_person_id(person_id)

        # Face is stronger identity evidence, so try it first whenever a usable
        # face is visible. Body ReID remains the fallback when face is absent.
        face_query = None
        if self.use_face_for_identity and face_vector is not None and face_quality >= self.face_min_quality:
            face_observations = self.pending_faces[key]
            face_observations.append(face_vector)
            if len(face_observations) >= self.face_min_observations:
                face_query = self._normalize(np.mean(face_observations[-self.face_min_observations :], axis=0))
                if face_query is not None:
                    person_id = self._match(
                        face_query,
                        table="face_identity_embeddings",
                        threshold=self.face_similarity_threshold,
                    )

        body_query = None
        if person_id is None and body_vector is not None:
            observations = self.pending[key]
            observations.append(body_vector)
            if len(observations) >= self.min_observations:
                body_query = self._normalize(np.mean(observations[-self.min_observations :], axis=0))
                if body_query is not None:
                    person_id = self._match(
                        body_query,
                        table="identity_embeddings",
                        threshold=self.similarity_threshold,
                    )

        if person_id is None and face_query is None and body_query is None:
            return None

        if person_id is None:
            person_id = self._reuse_or_create(body_embedding=body_query, face_embedding=face_query, face_quality=face_quality)
            if face_vector is not None and face_quality >= self.face_min_quality:
                self._add_face_observation(person_id, face_vector, face_quality)
                self._add_demographics(person_id, face_gender, face_age)
        else:
            if not self._claim_person(key, person_id):
                # The best gallery match is already active on another track.
                # Do not create a new identity for it. That turns duplicate
                # boxes on the same physical person into P000002/P000004-style
                # split identities. Leave the duplicate track unidentified
                # until either the real owner disappears or the track produces
                # genuinely different evidence later.
                return None
            if body_query is not None:
                self._update_centroid(person_id, body_query)
            if face_query is not None:
                self._add_face_observation(person_id, face_query, face_quality)
                self._add_demographics(person_id, face_gender, face_age)
        self._claim_person(key, person_id)
        self.pending.pop(key, None)
        self.pending_faces.pop(key, None)
        return self._format_person_id(person_id)

    def close(self) -> None:
        self.connection.close()

    def unassign_track(self, camera_id: str, track_id: int) -> None:
        self._release_key((camera_id, int(track_id)))
