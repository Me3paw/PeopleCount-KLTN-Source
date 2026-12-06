import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

SEED = 42


def prepare_replay(camera, camera_manifest, crowdhuman, output, expected_sample=None):
    original_yaml = camera / 'data.yaml'
    manifest = json.loads(camera_manifest.read_text())
    if (
        manifest.get('dataset') != 'camera1'
        or manifest.get('training_ready') is not True
        or manifest.get('held_out_clips_frozen') is not True
        or manifest.get('data_yaml_sha256') != sha256(original_yaml.read_bytes()).hexdigest()
    ):
        raise ValueError('Use the accepted Camera 1 manifest matching this dataset and held-out split.')

    camera_train = camera / 'images/train'
    camera_val = camera / 'images/val'
    camera_images = [p for p in camera_train.iterdir() if p.is_file()]
    if not camera_images or not camera_val.is_dir() or not any(p.is_file() for p in camera_val.iterdir()):
        raise ValueError('Camera 1 must have separate, nonempty images/train and images/val directories.')

    images = sorted(p.name for p in (crowdhuman / 'images/train').iterdir() if p.is_file())
    random.Random(SEED).shuffle(images)
    sample = images[:len(camera_images)]
    if len(sample) != len(camera_images):
        raise ValueError('CrowdHuman has fewer training images than Camera 1.')
    if expected_sample is not None and sample != expected_sample.read_text().splitlines():
        raise ValueError('Selected image names differ from the archived CrowdHuman sample.')

    labels = [crowdhuman / 'labels/train' / Path(name).with_suffix('.txt') for name in sample]
    missing = [label for label in labels if not label.is_file()]
    if missing:
        raise ValueError(f'Missing CrowdHuman labels for {len(missing)} selected images.')

    data_yaml = (
        'train:\n'
        f'  - {json.dumps(str(camera_train))}\n'
        f'  - {json.dumps(str(output / "images/train"))}\n'
        f'val: {json.dumps(str(camera_val))}\n'
        'names:\n'
        '  0: person\n'
    )
    manifest['data_yaml_sha256'] = sha256(data_yaml.encode()).hexdigest()
    manifest['crowdhuman_replay'] = {'seed': SEED, 'images': len(sample), 'list': 'crowdhuman_sample.txt'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.peoplecount-replay-') as tmp:
        stage = Path(tmp) / 'replay'
        target_images = stage / 'images/train'
        target_labels = stage / 'labels/train'
        target_images.mkdir(parents=True)
        target_labels.mkdir(parents=True)
        for name, label in zip(sample, labels, strict=True):
            shutil.copyfile(crowdhuman / 'images/train' / name, target_images / name)
            shutil.copyfile(label, target_labels / label.name)
        (stage / 'data.yaml').write_text(data_yaml)
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        (stage / 'crowdhuman_sample.txt').write_text('\n'.join(sample) + '\n')
        output.mkdir(mode=0o700)
        try:
            stage.chmod(0o700)
            stage.rename(output)
        except OSError:
            output.rmdir()
            raise
    return len(sample)


def main():
    parser = argparse.ArgumentParser(
        description='Prepare the shared D3/D4 replay dataset from an accepted Camera 1 split and grey-filled CrowdHuman.'
    )
    parser.add_argument('--camera', type=Path, required=True)
    parser.add_argument('--camera-manifest', type=Path, required=True)
    parser.add_argument('--crowdhuman', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--expected-sample', type=Path)
    args = parser.parse_args()
    try:
        count = prepare_replay(
            args.camera.resolve(), args.camera_manifest, args.crowdhuman.resolve(),
            args.out.resolve(), args.expected_sample,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f'{count} CrowdHuman images selected with seed {SEED}. Data and manifest saved to {args.out}.')


if __name__ == '__main__':
    main()
