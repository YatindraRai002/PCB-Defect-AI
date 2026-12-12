"""
Convert DeepPCB annotations to YOLO format and create dataset structure.
DeepPCB label IDs: 1=open, 2=short, 3=mousebite, 4=spur, 5=copper, 6=pin-hole
YOLO class IDs:    0=open, 1=short, 2=mousebite, 3=spur, 4=copper, 5=pin-hole
"""
import os
import shutil
from pathlib import Path

PCBDATA = Path("../PCBData")
OUT = Path("../yolo_dataset")
IMG_SIZE = 640

def convert_box(x1, y1, x2, y2):
    cx = (x1 + x2) / 2 / IMG_SIZE
    cy = (y1 + y2) / 2 / IMG_SIZE
    w  = (x2 - x1) / IMG_SIZE
    h  = (y2 - y1) / IMG_SIZE
    return cx, cy, w, h

def process_split(txt_file, split):
    img_dir = OUT / "images" / split
    lbl_dir = OUT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    lines = Path(txt_file).read_text().strip().splitlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        img_rel, ann_rel = parts[0], parts[1]

        # img_rel uses forward slashes like group00041/00041/00041000.jpg
        # but actual files are group00041/00041/00041000_test.jpg
        base = Path(img_rel).stem          # e.g. 00041000
        group = Path(img_rel).parts[0]     # e.g. group00041
        sub   = Path(img_rel).parts[1]     # e.g. 00041

        test_img = PCBDATA / group / sub / f"{base}_test.jpg"
        ann_file = PCBDATA / ann_rel

        if not test_img.exists() or not ann_file.exists():
            continue

        dst_img = img_dir / f"{group}_{base}.jpg"
        dst_lbl = lbl_dir / f"{group}_{base}.txt"

        shutil.copy2(test_img, dst_img)

        yolo_lines = []
        for ann_line in ann_file.read_text().strip().splitlines():
            ann_line = ann_line.strip()
            if not ann_line:
                continue
            vals = ann_line.split()
            if len(vals) < 5:
                continue
            x1, y1, x2, y2, cls = int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3]), int(vals[4])
            if cls == 0:
                continue
            yolo_cls = cls - 1
            cx, cy, w, h = convert_box(x1, y1, x2, y2)
            yolo_lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        dst_lbl.write_text("\n".join(yolo_lines))

    print(f"[{split}] processed {len(lines)} images -> {img_dir}")

def write_yaml():
    yaml = OUT / "pcb.yaml"
    yaml.write_text(
        f"path: {OUT.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 6\n"
        "names: ['open', 'short', 'mousebite', 'spur', 'copper', 'pin-hole']\n"
    )
    print(f"YAML written to {yaml}")

if __name__ == "__main__":
    process_split(PCBDATA / "trainval.txt", "train")
    process_split(PCBDATA / "test.txt",     "val")
    write_yaml()
    print("Done. Run train.py next.")
