"""Export reviewed paddle data and its validator for the Colab notebook. Never trains."""
from __future__ import annotations
import argparse
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pickvar.config import ROOT


def export_dataset(dataset, destination):
    dataset, destination = Path(dataset).resolve(), Path(destination).resolve()
    spec = importlib.util.spec_from_file_location('paddle_tool', ROOT/'scripts/14_paddle.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    counts = tool.validate(dataset)
    manifest = json.loads((dataset/'manifest.json').read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp.zip')
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for relative in ['scripts/14_paddle.py', 'pickvar/__init__.py', 'pickvar/config.py']:
                archive.write(ROOT/relative, relative)
            archive.write(dataset/'manifest.json', 'data/paddle_dataset/manifest.json')
            for item in manifest['images']:
                for key in ('image', 'label'):
                    source = (dataset/item[key]).resolve()
                    if not source.is_relative_to(dataset):
                        raise ValueError(f'File outside dataset: {source}')
                    archive.write(source, 'data/paddle_dataset/'+item[key])
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/paddle_dataset')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/paddle_colab.zip')
    args = parser.parse_args()
    counts = export_dataset(args.dataset, args.output)
    print(f'Đã đóng gói {counts}: {args.output.resolve()}')
    print('Upload zip vào My Drive/pickleball_var/paddle/ và mở notebooks/train_paddle_colab.ipynb.')


if __name__ == '__main__':
    main()
