"""Validate persistent person matching across new tracks and resolver restarts."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from reid import PersistentIdentityResolver


def observe(resolver: PersistentIdentityResolver, track_id: int, embedding: np.ndarray) -> str | None:
    person_id = None
    for frame_index in range(3):
        person_id = resolver.resolve(
            camera_id="test-camera",
            track_id=track_id,
            frame=np.zeros((16, 16, 3), dtype=np.uint8),
            bbox_xyxy=(1, 1, 10, 15),
            timestamp_seconds=float(frame_index),
            embedding=embedding,
        )
    return person_id


def main() -> None:
    with TemporaryDirectory() as directory:
        database = Path(directory) / "identities.sqlite3"
        first_embedding = np.array([1.0, 0.2, 0.1, 0.0], dtype=np.float32)
        same_person = np.array([0.98, 0.22, 0.09, 0.01], dtype=np.float32)
        different_person = np.array([0.0, 0.1, 0.2, 1.0], dtype=np.float32)

        resolver = PersistentIdentityResolver(database, min_observations=3, similarity_threshold=0.80)
        original_id = observe(resolver, 1, first_embedding)
        resolver.close()

        # A restarted app and a completely new temporary track must still map
        # the same appearance to the durable gallery identity.
        resolver = PersistentIdentityResolver(database, min_observations=3, similarity_threshold=0.80)
        returning_id = observe(resolver, 99, same_person)
        different_id = observe(resolver, 100, different_person)
        resolver.close()

        assert original_id is not None
        assert returning_id == original_id
        assert different_id is not None and different_id != original_id
        print(f"Original track 1 -> {original_id}")
        print(f"Returning track 99 -> {returning_id}")
        print(f"Different track 100 -> {different_id}")
        print("Persistent identity gallery: OK")


if __name__ == "__main__":
    main()

