"""Merge a mistakenly duplicated persistent identity into the correct one."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sqlite3

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent


def parse_person_id(value: str) -> int:
    normalized = value.upper().removeprefix("P")
    return int(normalized)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge duplicate person IDs in the local gallery")
    parser.add_argument("--keep", required=True, type=parse_person_id, help="Canonical ID to keep, e.g. P000002")
    parser.add_argument("--merge", required=True, type=parse_person_id, help="Duplicate ID to merge")
    parser.add_argument("--database", type=Path, default=PROJECT_DIR / "data" / "identity_gallery.sqlite3")
    args = parser.parse_args()
    database = args.database.resolve()
    if args.keep == args.merge:
        raise ValueError("--keep and --merge must be different")
    if not database.is_file():
        raise FileNotFoundError(database)

    backup = database.with_name(f"{database.name}.backup-{datetime.now():%Y%m%d-%H%M%S}")
    shutil.copy2(database, backup)
    connection = sqlite3.connect(database)
    try:
        connection.execute(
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
        connection.execute(
            """
            INSERT INTO identity_embeddings (person_id, embedding, dimension)
            SELECT i.person_id, i.embedding, i.dimension
            FROM identities AS i
            WHERE NOT EXISTS (
                SELECT 1 FROM identity_embeddings AS e WHERE e.person_id = i.person_id
            )
            """
        )
        connection.commit()
        rows = {}
        for person_id in (args.keep, args.merge):
            row = connection.execute(
                "SELECT embedding, dimension, sample_count FROM identities WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Person P{person_id:06d} does not exist")
            rows[person_id] = row

        keep_blob, keep_dimension, keep_count = rows[args.keep]
        merge_blob, merge_dimension, merge_count = rows[args.merge]
        if keep_dimension != merge_dimension:
            raise ValueError("Cannot merge identities with different embedding dimensions")
        keep_vector = np.frombuffer(keep_blob, dtype=np.float32)
        merge_vector = np.frombuffer(merge_blob, dtype=np.float32)
        combined = keep_vector * int(keep_count) + merge_vector * int(merge_count)
        combined /= max(float(np.linalg.norm(combined)), 1e-12)

        with connection:
            # Metadata columns were added after the original utility. Keep this
            # backward-compatible for older DBs.
            existing_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(identities)").fetchall()
            }
            metadata_updates = ""
            metadata_params: tuple[int, ...] = ()
            if {"male_votes", "female_votes", "age_sum", "age_count"}.issubset(existing_columns):
                meta = connection.execute(
                    "SELECT male_votes, female_votes, age_sum, age_count FROM identities WHERE person_id = ?",
                    (args.merge,),
                ).fetchone()
                metadata_updates = (
                    ", male_votes = male_votes + ?, female_votes = female_votes + ?, "
                    "age_sum = age_sum + ?, age_count = age_count + ?"
                )
                metadata_params = tuple(int(v) for v in meta)
            connection.execute(
                f"""
                UPDATE identities
                SET embedding = ?, sample_count = ?, updated_at = CURRENT_TIMESTAMP{metadata_updates}
                WHERE person_id = ?
                """,
                (
                    combined.astype(np.float32).tobytes(),
                    int(keep_count) + int(merge_count),
                    *metadata_params,
                    args.keep,
                ),
            )
            connection.execute(
                "UPDATE identity_embeddings SET person_id = ? WHERE person_id = ?",
                (args.keep, args.merge),
            )
            connection.execute(
                "UPDATE face_identity_embeddings SET person_id = ? WHERE person_id = ?",
                (args.keep, args.merge),
            )
            connection.execute("DELETE FROM identities WHERE person_id = ?", (args.merge,))
    finally:
        connection.close()

    print(f"Merged P{args.merge:06d} into P{args.keep:06d}")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    main()
