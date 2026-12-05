import argparse
import json
from pathlib import Path
from .markers import write_sheet
from .registration import align_tags


def main():
    parser = argparse.ArgumentParser(prog='scanmerge3d')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('markers', help='Print an A4 AprilTag sheet')
    p.add_argument('--first-id', type=int, default=0)
    p.add_argument('--count', type=int, default=20)
    p.add_argument('--size-mm', type=float, default=50)
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('align', help='Register metric 3D tag corner observations')
    p.add_argument('source', type=Path)
    p.add_argument('target', type=Path)
    p.add_argument('--threshold-mm', type=float, default=15)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'markers':
        if not 1 <= args.count <= 587:
            parser.error('count must be 1..587')
        print(write_sheet(args.output, range(args.first_id, args.first_id+args.count), args.size_mm))
    else:
        def read(path):
            data = json.loads(path.read_text())
            if data.get('units') != 'm' or data.get('family') != 'tag36h11':
                raise ValueError('Expected tag36h11 observations in meters')
            return data['corners']
        result = align_tags(read(args.source), read(args.target), args.threshold_mm/1000)
        with args.output.open('x') as f:
            json.dump(result, f, indent=2)
            f.write('\n')


if __name__ == '__main__':
    main()
