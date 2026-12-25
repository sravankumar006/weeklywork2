from pathlib import Path
from pypdf import PdfReader


ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024


class DocumentLoader:

    def __init__(self, base_dir: str | Path = "data/raw"):
        self.base_dir = Path(base_dir).resolve()

    def _validate_path(self, file_path: str | Path) -> Path:
        resolved = Path(file_path).resolve()

        if not resolved.is_relative_to(self.base_dir):
            raise ValueError(f"Access denied: {file_path} is outside {self.base_dir}.")

        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: {resolved}")

        if resolved.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {resolved.suffix}")

        if resolved.stat().st_size > MAX_FILE_SIZE_BYTES:
            raise ValueError(f"File exceeds {MAX_FILE_SIZE_BYTES} bytes limit: {resolved.name}")

        return resolved

    def load_file(self, file_path: str | Path) -> dict:
        path = self._validate_path(file_path)
        ext = path.suffix.lower()

        if ext in {".txt", ".md"}:
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                raise RuntimeError(f"Failed to read {path.name}: {exc}") from exc
        else:
            try:
                reader = PdfReader(str(path))
                if reader.is_encrypted:
                    raise ValueError(f"Encrypted PDF is not supported: {path.name}")
                pages = [page.extract_text() or "" for page in reader.pages]
                content = "\n\n".join(pages)
            except Exception as exc:
                raise RuntimeError(f"Failed to parse PDF {path.name}: {exc}") from exc

        return {
            "text": content,
            "metadata": {
                "source": path.name,
                "file_type": ext.lstrip("."),
            },
        }

    def load_directory(self) -> list[dict]:
        if not self.base_dir.exists() or not self.base_dir.is_dir():
            raise FileNotFoundError(f"Directory not found: {self.base_dir}")

        documents = []
        for path in sorted(self.base_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
                documents.append(self.load_file(path))

        return documents