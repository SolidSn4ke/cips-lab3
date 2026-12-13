import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from PIL import Image, ImageOps


def build_test_set(archive_path: str, labels_path: str, output_path: str):
    classes = [i for i in range(6)]
    with labels_path.open() as file:
        rows = list(csv.DictReader(file))

    filenames = [row["filename"] for row in rows]
    labels = [int(row["label"]) for row in rows]
    if not rows or len(set(filenames)) != len(filenames):
        raise ValueError("CSV должен содержать по одной строке на фотографию")

    if not all(map(lambda l: l in classes, labels)):
        raise ValueError(
            f"Допустимые метки — целые числа от 0 до 5. {labels} {classes}"
        )

    images = []
    with ZipFile(archive_path) as archive:
        photo_names = {
            entry.filename
            for entry in archive.infolist()
            if not entry.is_dir()
            and Path(entry.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        missing_labels = photo_names - set(filenames)
        missing_photos = set(filenames) - photo_names
        if missing_labels or missing_photos:
            raise ValueError(
                f"Фото без меток: {sorted(missing_labels)}"
                f"Метки без фото: {sorted(missing_photos)}"
            )

        for filename in filenames:
            with archive.open(filename) as file, Image.open(file) as photo:
                rgb = ImageOps.exif_transpose(photo).convert("RGB")
                resized = rgb.resize((64, 64), Image.Resampling.LANCZOS)
                images.append(np.asarray(resized, dtype=np.uint8))

    with h5py.File(output_path, "w") as data:
        data.create_dataset("test_set_x", data=np.stack(images), compression="gzip")
        data.create_dataset("test_set_y", data=labels)
        data.create_dataset("list_classes", data=classes)
        data.create_dataset(
            "source_filenames", data=filenames, dtype=h5py.string_dtype()
        )

    print(f"Создан {output_path}\nФото: {len(images)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_test_set(args.archive, args.labels, args.output)
