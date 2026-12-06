"""Upload and fetch research images and CSV files independently of the web UI."""

import csv
import io
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageOps

MAX_UPLOAD = 16 * 1024 * 1024
IMAGE_FORMATS = ("PNG", "JPEG", "BMP", "TIFF", "WEBP")
METADATA = "id, name, kind, size, created_at"


def read_image(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw), formats=IMAGE_FORMATS) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("Images must contain at most 24 megapixels.")
        return ImageOps.exif_transpose(image).convert("RGB")


def prepare_file(name: str, raw: bytes) -> tuple[str, bytes | None]:
    if not raw:
        raise ValueError("The file is empty.")
    if len(raw) > MAX_UPLOAD:
        raise ValueError("Files must be 16 MB or smaller.")
    if Path(name).suffix.lower() == ".csv":
        try:
            rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
            header = next(rows, [])
            if not any(cell.strip() for cell in header):
                raise ValueError("The CSV needs a header row.")
            for row in rows:
                if row and len(row) != len(header):
                    raise ValueError("CSV rows must have the same number of columns as the header.")
        except (UnicodeDecodeError, csv.Error) as exc:
            raise ValueError("Upload a valid UTF-8 CSV file.") from exc
        return "csv", None

    try:
        image = read_image(raw)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Upload a readable PNG, JPEG, BMP, TIFF, WebP, or CSV file.") from exc
    image.thumbnail((1200, 900))
    preview = io.BytesIO()
    image.save(preview, format="JPEG", quality=90)
    return "image", preview.getvalue()


class FileLibrary:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS files (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                size INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                contents BLOB NOT NULL, preview BLOB
            )""")

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def upload(self, name: str, raw: bytes) -> dict:
        name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if not name or len(name) > 255 or any(ord(char) < 32 for char in name):
            raise ValueError("Enter a valid filename of up to 255 characters.")
        kind, preview = prepare_file(name, raw)
        file_id = uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO files (id, name, kind, size, contents, preview) VALUES (?, ?, ?, ?, ?, ?)",
                (file_id, name, kind, len(raw), raw, preview),
            )
            return dict(db.execute(f"SELECT {METADATA} FROM files WHERE id = ?", (file_id,)).fetchone())

    def list_files(self) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute(f"SELECT {METADATA} FROM files ORDER BY created_at DESC, rowid DESC")
            return [dict(row) for row in rows]

    def fetch(self, file_id: str, *, preview: bool = False) -> tuple[dict, bytes] | None:
        column = "preview" if preview else "contents"
        with closing(self.connect()) as db:
            row = db.execute(f"SELECT {METADATA}, {column} FROM files WHERE id = ?", (file_id,)).fetchone()
        if row is None or row[column] is None:
            return None
        contents = dict(row)
        return contents, contents.pop(column)

    def delete(self, file_id: str) -> bool:
        with closing(self.connect()) as db, db:
            return db.execute("DELETE FROM files WHERE id = ?", (file_id,)).rowcount == 1
