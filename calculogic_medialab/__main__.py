"""Local CLI adapter; outputs JSON except for FFmpeg progress on stderr."""
import argparse
import json
import sys
import subprocess
from pathlib import Path
from .media import inspect_media
from .editing import EditPlan, create_plan
from .temporal import SourceRange
from .rendering import render
from .transcription import import_whisper_ndjson


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')


def main():
    parser = argparse.ArgumentParser(prog='medialab')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('inspect'); p.add_argument('source')
    p = sub.add_parser('plan'); p.add_argument('source'); p.add_argument('--keep', action='append', required=True, help='START_MS:END_MS, repeatable'); p.add_argument('--output', required=True)
    p = sub.add_parser('render'); p.add_argument('plan'); p.add_argument('output')
    p = sub.add_parser('import-transcript'); p.add_argument('ndjson'); p.add_argument('source'); p.add_argument('--sample-start-ms', type=int, required=True); p.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'inspect':
            result = inspect_media(args.source)
        elif args.command == 'plan':
            plan = create_plan(args.source, [SourceRange(*map(int, r.split(':'))) for r in args.keep])
            write_new(args.output, plan.to_dict())
            result = {'plan': args.output, 'expected_duration_ms': plan.duration_ms}
        elif args.command == 'render':
            plan = EditPlan.from_dict(json.loads(Path(args.plan).read_text(encoding='utf-8')))
            result = render(plan, args.output).probe  # the realization record stays in memory (U1)
        else:
            result = import_whisper_ndjson(args.ndjson, args.source, args.sample_start_ms)
            write_new(args.output, result)
            result = {'output': args.output, 'segments': len(result['segments'])}
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f'Media Lab: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
