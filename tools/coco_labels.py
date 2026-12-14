"""把 COCO 官方标注（instances_val2017.json）转换成 ultralytics 需要的 YOLO 格式标签，并生成图片列表

用法：python tools/coco_labels.py datasets/coco
输出：
  datasets/coco/labels/val2017/<图片名>.txt   每行「类别(0~79) cx cy w h」，坐标按图片宽高归一化
  datasets/coco/val2017.txt                   每行一张图的相对路径 ./images/val2017/xxx.jpg
  datasets/coco.yaml                          yolo val 用的数据集配置（含绝对路径，不进 git）
规则和 ultralytics 官方的 coco2017labels 一致：跳过 iscrowd=1 的标注；类别按官方 category_id 从小到大编成 0~79
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    ann = json.loads((root / "annotations/instances_val2017.json").read_text())
    cat_ids = sorted(c["id"] for c in ann["categories"])          # 91 套编号里实际用到的 80 个
    to80 = {cid: i for i, cid in enumerate(cat_ids)}
    imgs = {im["id"]: im for im in ann["images"]}

    rows = defaultdict(list)
    for a in ann["annotations"]:
        if a.get("iscrowd", 0):
            continue
        im = imgs[a["image_id"]]
        W, H = im["width"], im["height"]
        x, y, w, h = a["bbox"]                                    # COCO：左上角 + 宽高，单位像素
        if w <= 0 or h <= 0:
            continue
        rows[a["image_id"]].append(f"{to80[a['category_id']]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")

    out = root / "labels/val2017"
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for iid, im in sorted(imgs.items()):
        stem = Path(im["file_name"]).stem
        (out / f"{stem}.txt").write_text("\n".join(rows[iid]) + ("\n" if rows[iid] else ""))
        names.append(f"./images/val2017/{im['file_name']}")
    (root / "val2017.txt").write_text("\n".join(names) + "\n")
    # yolo val 用的数据集配置：path 写绝对路径（ultralytics 对相对路径会拼到它自己的 datasets 目录下）
    cat_names = {to80[c["id"]]: c["name"] for c in ann["categories"]}
    # ultralytics 要求 yaml 里必须有 train；只做验证，指向同一个列表即可（yolo val 不会读它）
    yaml = [f"path: {root.resolve()}", "train: val2017.txt", "val: val2017.txt", "names:"] + [f"  {i}: {cat_names[i]}" for i in range(80)]
    (root.parent / "coco.yaml").write_text("\n".join(yaml) + "\n")
    n_box = sum(len(v) for v in rows.values())
    print(f"已生成 {len(names)} 个标签文件（{n_box} 个框，跳过 iscrowd），图片列表 {root / 'val2017.txt'}")


if __name__ == "__main__":
    main()
