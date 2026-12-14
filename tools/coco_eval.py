"""用 pycocotools 计算一份 COCO 格式检测结果的 mAP（COCO 官方评估代码）

用法：python tools/coco_eval.py datasets/coco/annotations/instances_val2017.json 结果.json [名字]
评估全部 5000 张图：某张图没有任何检测结果，也按「全部漏检」计入，不会被跳过。
"""
import json
import sys

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def main():
    ann_path, det_path = sys.argv[1], sys.argv[2]
    name = sys.argv[3] if len(sys.argv) > 3 else det_path
    gt = COCO(ann_path)
    dets = json.load(open(det_path))
    if not dets:
        print(f"{name}：没有检测结果")
        sys.exit(1)
    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = sorted(gt.getImgIds())
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    print(f"\n{name}：{len(ev.params.imgIds)} 张图，{len(dets)} 个检测结果")
    print(f"mAP50-95 {s[0]:.4f}  mAP50 {s[1]:.4f}  mAP75 {s[2]:.4f}  AP_small {s[3]:.4f}  AP_medium {s[4]:.4f}  AP_large {s[5]:.4f}")


if __name__ == "__main__":
    main()
