import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = {
    'D1': 'd1_2026-11-02_005524',
    'D2': 'd2_2026-11-02_174122',
    'D3': 'd3_2026-11-02_174122',
    'D4': 'd4_2026-11-02_174122',
}


def evaluate(checkpoint, data, output, detector, device):
    from ultralytics import YOLO

    result = YOLO(str(checkpoint)).val(
        data=str(data), imgsz=960, batch=8, device=device, plots=False,
        save_json=True, project=str(output), name=detector, exist_ok=False,
        seed=42, verbose=False, workers=4,
    )
    box = result.box
    return {
        'precision': float(box.mp), 'recall': float(box.mr),
        'mAP50': float(box.map50), 'mAP50-95': float(box.map),
        'speed_ms': result.speed,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Compare D1/D2 against replay-trained D3/D4 on CrowdHuman validation.'
    )
    parser.add_argument('--crowdhuman-data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    data = args.crowdhuman_data.resolve(strict=True)
    output = args.out.resolve()

    os.environ['YOLO_AUTOINSTALL'] = 'false'
    sys.path.insert(0, str(ROOT / '04_MaNguon_Code/training'))
    from paper_cbam import register
    register()

    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for detector, folder in CHECKPOINTS.items():
        checkpoint = ROOT / '05_KetQuaThucNghiem' / folder / 'model.pt'
        results[detector] = evaluate(checkpoint, data, output, detector, args.device)
    delta = {
        f'{base}_to_{updated}': results[updated]['mAP50-95'] - results[base]['mAP50-95']
        for base, updated in (('D1', 'D3'), ('D2', 'D4'))
    }
    report = {'set': 'CrowdHuman validation', 'metrics': results, 'mAP50-95_delta': delta}
    (output / 'forgetting_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
