import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from deepface import DeepFace
from PIL import ExifTags, Image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def compute_sha256(file_path: Path) -> str:
    """Menghitung hash SHA-256 file untuk verifikasi integritas digital."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _dms_to_decimal(dms: tuple[Any, Any, Any], ref: str) -> float | None:
    """Mengonversi koordinat DMS (Degrees, Minutes, Seconds) ke desimal."""
    try:
        degrees = float(dms[0])
        minutes = float(dms[1])
        seconds = float(dms[2])
        decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
        if ref in ("S", "W"):
            decimal = -decimal
        return round(decimal, 6)
    except (TypeError, ValueError, ZeroDivisionError, IndexError):
        return None


def extract_exif(file_path: Path) -> dict[str, Any]:
    """Mengekstrak metadata EXIF dan koordinat GPS (jika ada) dari gambar."""
    result: dict[str, Any] = {
        "file": str(file_path),
        "sha256": compute_sha256(file_path),
        "exif": {},
        "gps": None,
    }

    with Image.open(file_path) as img:
        result["format"] = img.format
        result["size"] = {"width": img.width, "height": img.height}

        exif_data = img.getexif()
        if not exif_data:
            return result

        for tag_id, value in exif_data.items():
            tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
            result["exif"][tag_name] = (
                value.decode(errors="replace") if isinstance(value, bytes) else str(value)
            )

        try:
            gps_ifd = exif_data.get_ifd(ExifTags.IFD.GPSInfo)
            if gps_ifd:
                gps_parsed = {
                    ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()
                }
                lat = _dms_to_decimal(
                    gps_parsed.get("GPSLatitude"),
                    gps_parsed.get("GPSLatitudeRef", "N"),
                )
                lon = _dms_to_decimal(
                    gps_parsed.get("GPSLongitude"),
                    gps_parsed.get("GPSLongitudeRef", "E"),
                )
                if lat is not None and lon is not None:
                    result["gps"] = {"latitude": lat, "longitude": lon}
        except AttributeError:
            pass

    return result


def verify_pair(
    img1_path: Path,
    img2_path: Path,
    model_name: str = "Facenet512",
    detector_backend: str = "opencv",
) -> dict[str, Any]:
    """Membandingkan dua wajah secara lokal (1-ke-1)."""
    res = DeepFace.verify(
        img1_path=str(img1_path),
        img2_path=str(img2_path),
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=True,
    )
    return {
        "image_1": str(img1_path),
        "image_2": str(img2_path),
        "verified": bool(res["verified"]),
        "distance": round(float(res["distance"]), 4),
        "threshold": float(res["threshold"]),
        "model": res["model"],
        "detector": detector_backend,
    }


def search_gallery(
    query_path: Path,
    gallery_dir: Path,
    model_name: str = "Facenet512",
    detector_backend: str = "opencv",
) -> dict[str, Any]:
    """Mencari kecocokan wajah target di dalam folder gambar lokal."""
    candidates = [
        p
        for p in sorted(gallery_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p.resolve() != query_path.resolve()
    ]

    matches: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for candidate in candidates:
        try:
            res = verify_pair(
                query_path,
                candidate,
                model_name=model_name,
                detector_backend=detector_backend,
            )
            if res["verified"]:
                matches.append(res)
        except Exception as exc:
            errors.append({"file": str(candidate), "error": str(exc)})

    matches.sort(key=lambda x: x["distance"])
    return {
        "query": str(query_path),
        "gallery": str(gallery_dir),
        "total_scanned": len(candidates),
        "matches_found": len(matches),
        "matches": matches,
        "skipped_or_errors": errors,
    }


def save_or_print(data: dict[str, Any], output_path: Path | None) -> None:
    """Menampilkan hasil ke terminal dan menyimpannya ke JSON jika diminta."""
    formatted = json.dumps(data, indent=2, ensure_ascii=False)
    print(formatted)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(formatted, encoding="utf-8")
        print(f"\nLaporan disimpan ke: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Alat Forensik Gambar & Verifikasi Biometrik Lokal"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: inspect
    p_inspect = subparsers.add_parser("inspect", help="Ekstrak hash SHA-256, EXIF, dan GPS")
    p_inspect.add_argument("image", type=Path, help="Path file gambar")
    p_inspect.add_argument("-o", "--output", type=Path, help="Simpan hasil ke file JSON")

    # Subcommand: verify
    p_verify = subparsers.add_parser("verify", help="Verifikasi kemiripan 2 gambar wajah")
    p_verify.add_argument("image1", type=Path, help="Gambar referensi")
    p_verify.add_argument("image2", type=Path, help="Gambar pembanding")
    p_verify.add_argument("--model", default="Facenet512", help="Model DeepFace (default: Facenet512)")
    p_verify.add_argument("--detector", default="opencv", help="Detektor wajah (default: opencv)")
    p_verify.add_argument("-o", "--output", type=Path, help="Simpan hasil ke file JSON")

    # Subcommand: search
    p_search = subparsers.add_parser("search", help="Cari kecocokan wajah di folder lokal")
    p_search.add_argument("query", type=Path, help="Gambar wajah target")
    p_search.add_argument("gallery", type=Path, help="Folder berisi koleksi gambar lokal")
    p_search.add_argument("--model", default="Facenet512", help="Model DeepFace (default: Facenet512)")
    p_search.add_argument("--detector", default="opencv", help="Detektor wajah (default: opencv)")
    p_search.add_argument("-o", "--output", type=Path, help="Simpan hasil ke file JSON")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "inspect":
        if not args.image.is_file():
            parser.error(f"File tidak ditemukan: {args.image}")
        data = extract_exif(args.image)
        save_or_print(data, args.output)

    elif args.command == "verify":
        for p in (args.image1, args.image2):
            if not p.is_file():
                parser.error(f"File tidak ditemukan: {p}")
        data = verify_pair(args.image1, args.image2, args.model, args.detector)
        save_or_print(data, args.output)

    elif args.command == "search":
        if not args.query.is_file():
            parser.error(f"File query tidak ditemukan: {args.query}")
        if not args.gallery.is_dir():
            parser.error(f"Folder gallery tidak ditemukan: {args.gallery}")
        data = search_gallery(args.query, args.gallery, args.model, args.detector)
        save_or_print(data, args.output)


if __name__ == "__main__":
    main()