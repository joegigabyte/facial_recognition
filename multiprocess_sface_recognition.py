"""Find photos containing known faces with OpenCV YuNet and SFace.

Edit the USER CONFIGURATION section below, then run this file directly:

    python multiprocess_sface_recognition.py

Known-face embeddings are stored in one shared-memory block. Each recognition
worker reads that block without copying it. OpenCV model objects cannot safely
be shared between processes, so each worker loads one model pair and reuses it
for all images assigned to that worker.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import sqlite3
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Callable, Iterable, Iterator, TypeVar

import cv2
import numpy as np

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # macOS, Linux, and other Unix-like systems
    msvcrt = None  # type: ignore[assignment]


# ======================== USER CONFIGURATION ========================
#
# Replace the example paths below with paths on your computer.
#
# macOS/Linux absolute path example:
#     Path("/Users/your_name/Pictures/known_faces")
#
# Windows absolute path example (forward slashes avoid backslash escaping):
#     Path("C:/Users/your_name/Pictures/known_faces")
#
# Relative path example (resolved from this Python file's directory):
#     Path("encode_folder")
#
# Both image directories are searched recursively, including subfolders.

KNOWN_IMAGES_DIR = Path("REPLACE_ME/known_face_photos")
UNKNOWN_IMAGES_DIR = Path("REPLACE_ME/unknown_photos")
MATCHED_FACES_FILE = Path("REPLACE_ME/output/matched_faces.txt")

# See MODEL_SETUP.md for download links and setup instructions.
YUNET_MODEL_PATH = Path(
    "REPLACE_ME/models/face_detection_yunet_2026may.onnx"
)
SFACE_MODEL_PATH = Path(
    "REPLACE_ME/models/face_recognition_sface_2021dec.onnx"
)

# Each worker loads its own model pair. More workers can be faster, but use
# more memory. Start with 2-4 workers on a typical Mac or Windows PC.
MAX_WORKERS = 4

# A face is considered known when its cosine similarity is at least this
# value. Increasing it makes matching stricter; decreasing it makes matching
# more permissive. 0.363 is OpenCV's documented SFace starting threshold.
COSINE_MATCH_THRESHOLD = 0.363

# YuNet detection confidence. Lower values find more possible faces but can
# also add false detections.
FACE_DETECTION_THRESHOLD = 0.90

# Extension matching is case-insensitive. See SUPPORTED_IMAGE_EXTENSIONS.md.
SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

# ===================================================================


SCRIPT_DIR = Path(__file__).resolve().parent
SIMILARITY_CHUNK_SIZE = 4096
TASKS_PER_WORKER_BUFFER = 2

_PLACEHOLDER_MARKERS = (
    "/path/to/",
    "\\path\\to\\",
    "your_name",
    "replace_me",
)

_DETECTOR: cv2.FaceDetectorYN | None = None
_RECOGNIZER: cv2.FaceRecognizerSF | None = None
_KNOWN_SHARED_MEMORY: shared_memory.SharedMemory | None = None
_KNOWN_EMBEDDINGS: np.ndarray | None = None
_MATCH_THRESHOLD: float = COSINE_MATCH_THRESHOLD

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class ConfigurationError(ValueError):
    """Raised when the editable configuration section is incomplete."""


class RecognitionError(RuntimeError):
    """Raised when recognition cannot safely continue."""


@dataclass(frozen=True)
class Settings:
    known_images_dir: Path
    unknown_images_dir: Path
    matched_faces_file: Path
    yunet_model_path: Path
    sface_model_path: Path
    max_workers: int
    cosine_match_threshold: float
    face_detection_threshold: float
    supported_extensions: frozenset[str]


@dataclass
class KnownImageResult:
    path: str
    detected_faces: int
    embeddings: np.ndarray | None
    error: str | None = None


@dataclass
class UnknownImageResult:
    relative_path: str
    status: str
    detected_faces: int = 0
    error: str | None = None


@dataclass
class RunSummary:
    known_images: int = 0
    known_faces: int = 0
    known_files_without_embeddings: int = 0
    discovered_unknown_images: int = 0
    skipped_existing: int = 0
    processed_unknown_images: int = 0
    matched: int = 0
    unmatched: int = 0
    face_free: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0


def _resolve_path(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path.resolve(strict=False)


def _contains_placeholder(path: Path) -> bool:
    value = str(path).lower()
    return any(marker in value for marker in _PLACEHOLDER_MARKERS)


def _model_file_problem(path: Path) -> str | None:
    """Return a helpful error for common bad model downloads."""
    try:
        size = path.stat().st_size
        with path.open("rb") as model_file:
            header = model_file.read(256).lower()
    except OSError as exc:
        return str(exc)

    if size < 1_024:
        return "the file is too small to be an ONNX model"
    if header.startswith(b"version https://git-lfs.github.com/spec"):
        return "the file is a Git LFS pointer, not the ONNX model"
    if b"<html" in header or b"<!doctype html" in header:
        return "the file is an HTML download page, not the ONNX model"
    return None


@contextmanager
def _exclusive_output_lock(output_path: Path) -> Iterator[None]:
    """Hold a cross-platform lock while reading and updating the output.

    A separate one-byte lock file avoids modifying the matched-path text file.
    The lock file intentionally remains beside the output after a run.
    """
    lock_path = output_path.with_name(f"{output_path.name}.lock")
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            if msvcrt is None:
                raise RuntimeError("Windows file-locking support is unavailable")

            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()

            # msvcrt locks from the current byte offset. Retry until another
            # instance releases its one-byte lock.
            lock_file.seek(0)
            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)

            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            if fcntl is None:
                raise RuntimeError("Unix file-locking support is unavailable")
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def load_settings() -> Settings:
    """Resolve and validate values from the USER CONFIGURATION section."""
    raw_paths = {
        "KNOWN_IMAGES_DIR": KNOWN_IMAGES_DIR,
        "UNKNOWN_IMAGES_DIR": UNKNOWN_IMAGES_DIR,
        "MATCHED_FACES_FILE": MATCHED_FACES_FILE,
        "YUNET_MODEL_PATH": YUNET_MODEL_PATH,
        "SFACE_MODEL_PATH": SFACE_MODEL_PATH,
    }

    placeholder_names = [
        name for name, path in raw_paths.items() if _contains_placeholder(path)
    ]
    if placeholder_names:
        joined = ", ".join(placeholder_names)
        raise ConfigurationError(
            f"Edit these placeholder values near the beginning of this file: {joined}"
        )

    resolved = {name: _resolve_path(path) for name, path in raw_paths.items()}
    errors: list[str] = []

    for name in ("KNOWN_IMAGES_DIR", "UNKNOWN_IMAGES_DIR"):
        path = resolved[name]
        if not path.is_dir():
            errors.append(f"{name} is not a directory: {path}")

    for name in ("YUNET_MODEL_PATH", "SFACE_MODEL_PATH"):
        path = resolved[name]
        if not path.is_file():
            errors.append(f"{name} is not a file: {path}")
        else:
            problem = _model_file_problem(path)
            if problem:
                errors.append(f"{name} is invalid ({problem}): {path}")

    output_path = resolved["MATCHED_FACES_FILE"]
    if output_path.exists() and output_path.is_dir():
        errors.append(f"MATCHED_FACES_FILE points to a directory: {output_path}")

    if not isinstance(MAX_WORKERS, int) or isinstance(MAX_WORKERS, bool):
        errors.append("MAX_WORKERS must be an integer")
    elif MAX_WORKERS < 1:
        errors.append("MAX_WORKERS must be at least 1")

    if not 0.0 <= COSINE_MATCH_THRESHOLD <= 1.0:
        errors.append("COSINE_MATCH_THRESHOLD must be between 0.0 and 1.0")
    if not 0.0 < FACE_DETECTION_THRESHOLD <= 1.0:
        errors.append("FACE_DETECTION_THRESHOLD must be greater than 0.0 and at most 1.0")

    normalized_extensions: set[str] = set()
    for extension in SUPPORTED_IMAGE_EXTENSIONS:
        if not isinstance(extension, str) or not extension.strip():
            errors.append("SUPPORTED_IMAGE_EXTENSIONS must contain nonempty strings")
            continue
        normalized = extension.lower()
        if not normalized.startswith("."):
            normalized = f".{normalized}"
        normalized_extensions.add(normalized)
    if not normalized_extensions:
        errors.append("SUPPORTED_IMAGE_EXTENSIONS cannot be empty")

    if errors:
        raise ConfigurationError("\n".join(errors))

    available_cpus = os.cpu_count() or 1
    return Settings(
        known_images_dir=resolved["KNOWN_IMAGES_DIR"],
        unknown_images_dir=resolved["UNKNOWN_IMAGES_DIR"],
        matched_faces_file=output_path,
        yunet_model_path=resolved["YUNET_MODEL_PATH"],
        sface_model_path=resolved["SFACE_MODEL_PATH"],
        max_workers=min(MAX_WORKERS, available_cpus),
        cosine_match_threshold=float(COSINE_MATCH_THRESHOLD),
        face_detection_threshold=float(FACE_DETECTION_THRESHOLD),
        supported_extensions=frozenset(normalized_extensions),
    )


def iter_image_paths(root: Path, extensions: frozenset[str]) -> Iterator[Path]:
    """Yield supported images recursively without building a full path list."""
    for current_directory, directory_names, file_names in os.walk(root):
        directory_names.sort()
        file_names.sort()
        current_path = Path(current_directory)
        for file_name in file_names:
            path = current_path / file_name
            if path.suffix.lower() in extensions:
                yield path


def _initialize_models(
    yunet_model_path: str,
    sface_model_path: str,
    detection_threshold: float,
) -> None:
    """Load one model pair for the lifetime of the current worker."""
    global _DETECTOR, _RECOGNIZER

    cv2.setNumThreads(1)
    _DETECTOR = cv2.FaceDetectorYN.create(
        yunet_model_path,
        "",
        (320, 320),
        detection_threshold,
        0.3,
        5_000,
    )
    _RECOGNIZER = cv2.FaceRecognizerSF.create(sface_model_path, "")


def _close_worker_shared_memory() -> None:
    global _KNOWN_SHARED_MEMORY, _KNOWN_EMBEDDINGS
    _KNOWN_EMBEDDINGS = None
    if _KNOWN_SHARED_MEMORY is not None:
        try:
            _KNOWN_SHARED_MEMORY.close()
        except BufferError:
            pass
        _KNOWN_SHARED_MEMORY = None


def _initialize_match_worker(
    yunet_model_path: str,
    sface_model_path: str,
    detection_threshold: float,
    shared_memory_name: str,
    embedding_shape: tuple[int, int],
    embedding_dtype: str,
    match_threshold: float,
) -> None:
    global _KNOWN_SHARED_MEMORY, _KNOWN_EMBEDDINGS, _MATCH_THRESHOLD

    _initialize_models(yunet_model_path, sface_model_path, detection_threshold)

    # Python 3.13+ supports track=False. The parent owns cleanup, so workers
    # should not ask their resource trackers to unlink the shared block.
    try:
        _KNOWN_SHARED_MEMORY = shared_memory.SharedMemory(
            name=shared_memory_name,
            track=False,
        )
    except TypeError:
        _KNOWN_SHARED_MEMORY = shared_memory.SharedMemory(name=shared_memory_name)

    _KNOWN_EMBEDDINGS = np.ndarray(
        embedding_shape,
        dtype=np.dtype(embedding_dtype),
        buffer=_KNOWN_SHARED_MEMORY.buf,
    )
    _KNOWN_EMBEDDINGS.flags.writeable = False
    _MATCH_THRESHOLD = match_threshold
    atexit.register(_close_worker_shared_memory)


def _load_image(path: str) -> np.ndarray:
    # cv2.imread() cannot reliably open Unicode paths on every Windows build.
    # Open the file through Python (which uses Windows' Unicode file APIs),
    # read into one NumPy buffer, and let OpenCV decode the buffer instead.
    try:
        with Path(path).open("rb") as image_file:
            encoded_image = np.fromfile(image_file, dtype=np.uint8)
    except OSError as exc:
        raise ValueError(
            f"could not read image bytes: {exc}. If this is a OneDrive file, "
            "make sure it is downloaded and available offline"
        ) from exc

    if encoded_image.size == 0:
        raise ValueError("the image file is empty")

    image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(
            "OpenCV could not decode the image data; the file may be corrupt "
            "or use a codec unavailable in this OpenCV build"
        )
    return image


def _detect_faces(image: np.ndarray) -> np.ndarray:
    if _DETECTOR is None:
        raise RuntimeError("YuNet is not initialized")

    height, width = image.shape[:2]
    _DETECTOR.setInputSize((width, height))
    _unused, faces = _DETECTOR.detect(image)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def _extract_embedding(image: np.ndarray, face: np.ndarray) -> np.ndarray:
    if _RECOGNIZER is None:
        raise RuntimeError("SFace is not initialized")

    aligned_face = _RECOGNIZER.alignCrop(image, face)
    embedding = _RECOGNIZER.feature(aligned_face).reshape(-1).astype(
        np.float32,
        copy=False,
    )
    norm = float(np.linalg.norm(embedding))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("SFace produced an invalid zero-length embedding")
    embedding /= norm
    return embedding


def _encode_known_image(path: str) -> KnownImageResult:
    try:
        image = _load_image(path)
        faces = _detect_faces(image)
    except Exception as exc:
        return KnownImageResult(path, 0, None, str(exc))

    if len(faces) == 0:
        return KnownImageResult(path, 0, None)

    embeddings: list[np.ndarray] = []
    errors: list[str] = []
    for index, face in enumerate(faces):
        try:
            embeddings.append(_extract_embedding(image, face))
        except Exception as exc:
            errors.append(f"face {index + 1}: {exc}")

    if not embeddings:
        message = "; ".join(errors) or "no face embeddings were produced"
        return KnownImageResult(path, len(faces), None, message)

    matrix = np.stack(embeddings).astype(np.float32, copy=False)
    warning = "; ".join(errors) if errors else None
    return KnownImageResult(path, len(faces), matrix, warning)


def _matches_known(embedding: np.ndarray) -> bool:
    if _KNOWN_EMBEDDINGS is None:
        raise RuntimeError("Known-face shared memory is not initialized")

    for start in range(0, len(_KNOWN_EMBEDDINGS), SIMILARITY_CHUNK_SIZE):
        known_chunk = _KNOWN_EMBEDDINGS[
            start : start + SIMILARITY_CHUNK_SIZE
        ]
        similarities = known_chunk @ embedding
        if bool(np.any(similarities >= _MATCH_THRESHOLD)):
            return True
    return False


def _recognize_unknown_image(task: tuple[str, str]) -> UnknownImageResult:
    path, relative_path = task
    try:
        image = _load_image(path)
        faces = _detect_faces(image)
    except Exception as exc:
        return UnknownImageResult(relative_path, "failed", error=str(exc))

    if len(faces) == 0:
        return UnknownImageResult(relative_path, "face_free")

    successful_embeddings = 0
    errors: list[str] = []
    for index, face in enumerate(faces):
        try:
            embedding = _extract_embedding(image, face)
            successful_embeddings += 1
            if _matches_known(embedding):
                return UnknownImageResult(
                    relative_path,
                    "matched",
                    detected_faces=len(faces),
                )
        except Exception as exc:
            errors.append(f"face {index + 1}: {exc}")

    if successful_embeddings == 0:
        return UnknownImageResult(
            relative_path,
            "failed",
            detected_faces=len(faces),
            error="; ".join(errors) or "no face embeddings were produced",
        )

    warning = "; ".join(errors) if errors else None
    return UnknownImageResult(
        relative_path,
        "unmatched",
        detected_faces=len(faces),
        error=warning,
    )


def _bounded_map(
    executor: ProcessPoolExecutor,
    function: Callable[[InputT], OutputT],
    items: Iterable[InputT],
    max_pending: int,
) -> Iterator[OutputT]:
    """Like executor.map, but never retain more than max_pending futures."""
    iterator = iter(items)
    pending: deque[Future[OutputT]] = deque()

    for _ in range(max_pending):
        try:
            pending.append(executor.submit(function, next(iterator)))
        except StopIteration:
            break

    while pending:
        future = pending.popleft()
        yield future.result()
        try:
            pending.append(executor.submit(function, next(iterator)))
        except StopIteration:
            pass


def _encode_all_known_faces(
    settings: Settings,
    summary: RunSummary,
) -> np.ndarray:
    embedding_batches: list[np.ndarray] = []
    process_context = mp.get_context("spawn")
    executor = ProcessPoolExecutor(
        max_workers=settings.max_workers,
        mp_context=process_context,
        initializer=_initialize_models,
        initargs=(
            str(settings.yunet_model_path),
            str(settings.sface_model_path),
            settings.face_detection_threshold,
        ),
    )

    try:
        known_paths = (
            str(path)
            for path in iter_image_paths(
                settings.known_images_dir,
                settings.supported_extensions,
            )
        )
        for result in _bounded_map(
            executor,
            _encode_known_image,
            known_paths,
            settings.max_workers * TASKS_PER_WORKER_BUFFER,
        ):
            summary.known_images += 1
            if result.embeddings is None:
                summary.known_files_without_embeddings += 1
                detail = result.error or "no faces detected"
                print(f"Known image skipped: {result.path} ({detail})", file=sys.stderr)
                continue

            embedding_batches.append(result.embeddings)
            summary.known_faces += len(result.embeddings)
            if result.error:
                print(
                    f"Known image partially encoded: {result.path} ({result.error})",
                    file=sys.stderr,
                )
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    if not embedding_batches:
        raise RecognitionError(
            "No known faces were encoded. Check the known-image directory, "
            "image files, and FACE_DETECTION_THRESHOLD."
        )

    embedding_widths = {batch.shape[1] for batch in embedding_batches}
    if len(embedding_widths) != 1:
        raise RecognitionError("Known faces produced inconsistent embedding sizes")

    return np.concatenate(embedding_batches, axis=0).astype(
        np.float32,
        copy=False,
    )


def _create_existing_path_index(
    output_file,
    database: sqlite3.Connection,
) -> int:
    database.execute(
        "CREATE TABLE existing_paths (relative_path TEXT PRIMARY KEY)"
    )
    output_file.seek(0)
    imported = 0
    batch: list[tuple[str]] = []

    for raw_line in output_file:
        relative_path = raw_line.rstrip("\r\n")
        if not relative_path:
            continue
        batch.append((relative_path,))
        if len(batch) >= 1_000:
            before = database.total_changes
            database.executemany(
                "INSERT OR IGNORE INTO existing_paths VALUES (?)",
                batch,
            )
            imported += database.total_changes - before
            batch.clear()

    if batch:
        before = database.total_changes
        database.executemany(
            "INSERT OR IGNORE INTO existing_paths VALUES (?)",
            batch,
        )
        imported += database.total_changes - before

    database.commit()
    output_file.seek(0, os.SEEK_END)
    return imported


def _path_is_indexed(database: sqlite3.Connection, relative_path: str) -> bool:
    row = database.execute(
        "SELECT 1 FROM existing_paths WHERE relative_path = ?",
        (relative_path,),
    ).fetchone()
    return row is not None


def _unknown_tasks(
    settings: Settings,
    database: sqlite3.Connection,
    summary: RunSummary,
) -> Iterator[tuple[str, str]]:
    for path in iter_image_paths(
        settings.unknown_images_dir,
        settings.supported_extensions,
    ):
        summary.discovered_unknown_images += 1
        relative_path = path.relative_to(settings.unknown_images_dir).as_posix()

        if "\n" in relative_path or "\r" in relative_path:
            summary.failed += 1
            print(
                f"Unknown image skipped because its name contains a newline: {path}",
                file=sys.stderr,
            )
            continue

        if _path_is_indexed(database, relative_path):
            summary.skipped_existing += 1
            continue

        yield str(path), relative_path


def _process_unknown_faces(
    settings: Settings,
    shared_block: shared_memory.SharedMemory,
    embedding_shape: tuple[int, int],
    output_file,
    database: sqlite3.Connection,
    summary: RunSummary,
) -> None:
    process_context = mp.get_context("spawn")
    executor = ProcessPoolExecutor(
        max_workers=settings.max_workers,
        mp_context=process_context,
        initializer=_initialize_match_worker,
        initargs=(
            str(settings.yunet_model_path),
            str(settings.sface_model_path),
            settings.face_detection_threshold,
            shared_block.name,
            embedding_shape,
            np.dtype(np.float32).str,
            settings.cosine_match_threshold,
        ),
    )

    try:
        tasks = _unknown_tasks(settings, database, summary)
        for result in _bounded_map(
            executor,
            _recognize_unknown_image,
            tasks,
            settings.max_workers * TASKS_PER_WORKER_BUFFER,
        ):
            summary.processed_unknown_images += 1

            if result.status == "matched":
                cursor = database.execute(
                    "INSERT OR IGNORE INTO existing_paths VALUES (?)",
                    (result.relative_path,),
                )
                if cursor.rowcount == 1:
                    output_file.write(f"{result.relative_path}\n")
                    output_file.flush()
                    summary.matched += 1
                else:
                    summary.skipped_existing += 1
            elif result.status == "unmatched":
                summary.unmatched += 1
                if result.error:
                    print(
                        f"Some faces could not be encoded in "
                        f"{result.relative_path}: {result.error}",
                        file=sys.stderr,
                    )
            elif result.status == "face_free":
                summary.face_free += 1
            else:
                summary.failed += 1
                print(
                    f"Unknown image failed: {result.relative_path} "
                    f"({result.error or 'unknown error'})",
                    file=sys.stderr,
                )
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def run_recognition(settings: Settings) -> RunSummary:
    """Run enrollment and recognition, returning counts rather than file lists."""
    started = time.monotonic()
    summary = RunSummary()

    print("Encoding known faces...")
    known_embeddings = _encode_all_known_faces(settings, summary)
    embedding_shape = known_embeddings.shape

    shared_block = shared_memory.SharedMemory(
        create=True,
        size=known_embeddings.nbytes,
    )
    try:
        shared_view = np.ndarray(
            embedding_shape,
            dtype=np.float32,
            buffer=shared_block.buf,
        )
        shared_view[:] = known_embeddings

        # Recognition workers use the shared view. Remove the parent-side
        # matrix references before starting them so there is no second copy.
        del shared_view
        del known_embeddings

        settings.matched_faces_file.parent.mkdir(parents=True, exist_ok=True)
        with _exclusive_output_lock(settings.matched_faces_file):
            with settings.matched_faces_file.open(
                "a+",
                encoding="utf-8",
                buffering=1,
                newline="\n",
            ) as output_file:
                with tempfile.TemporaryDirectory(
                    prefix="sface_path_index_"
                ) as temp_directory:
                    database_path = Path(temp_directory) / "existing.sqlite3"
                    # A sqlite3 connection's context manager only manages
                    # transactions; it does not close the connection. Close
                    # it explicitly before TemporaryDirectory tries to remove
                    # the database file, which Windows otherwise keeps locked.
                    with closing(
                        sqlite3.connect(database_path)
                    ) as database, database:
                        database.execute("PRAGMA journal_mode = OFF")
                        database.execute("PRAGMA synchronous = OFF")
                        indexed = _create_existing_path_index(output_file, database)
                        print(
                            f"Loaded {indexed} existing matched path(s); "
                            f"processing unknown images..."
                        )
                        _process_unknown_faces(
                            settings,
                            shared_block,
                            embedding_shape,
                            output_file,
                            database,
                            summary,
                        )
                        database.commit()
    finally:
        shared_block.close()
        try:
            shared_block.unlink()
        except FileNotFoundError:
            pass

    summary.elapsed_seconds = time.monotonic() - started
    return summary


def print_summary(summary: RunSummary) -> None:
    print("\nRecognition complete")
    print(f"  Known images scanned:       {summary.known_images}")
    print(f"  Known faces encoded:        {summary.known_faces}")
    print(
        f"  Known files skipped:        "
        f"{summary.known_files_without_embeddings}"
    )
    print(
        f"  Unknown images discovered:  "
        f"{summary.discovered_unknown_images}"
    )
    print(f"  Previously recorded:        {summary.skipped_existing}")
    print(f"  Unknown images processed:   {summary.processed_unknown_images}")
    print(f"  New matching images:        {summary.matched}")
    print(f"  Nonmatching images:         {summary.unmatched}")
    print(f"  Images without faces:       {summary.face_free}")
    print(f"  Failed images:              {summary.failed}")
    print(f"  Elapsed seconds:            {summary.elapsed_seconds:.2f}")


def main() -> int:
    try:
        settings = load_settings()
        summary = run_recognition(settings)
    except ConfigurationError as exc:
        print(f"Configuration error:\n{exc}", file=sys.stderr)
        print(
            "\nEdit the USER CONFIGURATION section near the beginning of "
            "multiprocess_sface_recognition.py. See MODEL_SETUP.md and "
            "SUPPORTED_IMAGE_EXTENSIONS.md for help.",
            file=sys.stderr,
        )
        return 2
    except KeyboardInterrupt:
        print("\nRecognition interrupted by the user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Recognition failed: {exc}", file=sys.stderr)
        return 1

    print_summary(summary)
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
