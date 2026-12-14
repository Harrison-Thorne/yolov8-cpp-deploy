"""对比 C++ 和 Python(ultralytics) 的检测结果 —— PCB M2 的验收标准：同一张图，框坐标差 < 2 像素
用法：python3 compare.py cpp_result.txt runs/detect/predict/labels/bus.txt 810 1080
两个文件都是 YOLO 格式：每行「类别 cx cy w h 分数」，坐标按原图宽高归一化
只用 Python 标准库，不需要装任何包
"""
import sys


def load(path, W, H):
    boxes = []
    for line in open(path):
        p = line.split()
        if len(p) < 6:
            continue
        c, cx, cy, w, h, s = int(p[0]), *map(float, p[1:6])
        boxes.append((c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H, s))
    return boxes


def iou(a, b):
    iw = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ih = max(0.0, min(a[4], b[4]) - max(a[2], b[2]))
    inter = iw * ih
    union = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / union if union > 0 else 0.0


def main():
    cpp_path, py_path, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    cpp, py = load(cpp_path, W, H), load(py_path, W, H)
    print(f"C++ {len(cpp)} 个框，Python {len(py)} 个框")
    used, worst = set(), 0.0
    for b in py:
        cands = [(iou(a, b), i) for i, a in enumerate(cpp) if i not in used and a[0] == b[0]]
        if not cands or max(cands)[0] < 0.5:
            print(f"  Python 的 类别{b[0]} 分数{b[5]:.2f}：C++ 里没有对应的框")
            continue
        v, i = max(cands)
        used.add(i)
        a = cpp[i]
        d = max(abs(a[k] - b[k]) for k in range(1, 5))
        worst = max(worst, d)
        print(f"  类别{b[0]:>3}  分数 py {b[5]:.3f} / cpp {a[5]:.3f}  IoU {v:.4f}  坐标最大差 {d:.2f} px")
    for i, a in enumerate(cpp):
        if i not in used:
            print(f"  C++ 多出：类别{a[0]} 分数{a[5]:.2f}")
    print(f"坐标最大差 {worst:.2f} px → {'通过' if worst < 2 else '不通过'}（标准 < 2 px）")


if __name__ == "__main__":
    main()
