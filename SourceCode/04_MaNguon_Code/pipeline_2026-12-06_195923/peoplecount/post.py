"""Commands after the freeze (package 008, PKG_B): analyse (A13), gradcam (A13), demo and censor (A14).

Kept apart from __main__ so the frozen package's command module is unchanged.
Run: python -m peoplecount.post <command> ...
"""
import argparse
import json
from pathlib import Path
import sys

from . import io


def main(argv=None):
    p = argparse.ArgumentParser(prog='peoplecount.post')
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('analyse')
    s.add_argument('--run', required=True, help='finished final-run or rehearsal folder')
    s.add_argument('--out', required=True)
    s = sub.add_parser('gradcam')
    s.add_argument('--run', required=True)
    s.add_argument('--set', required=True, choices=('camera1', 'camera2'))
    s.add_argument('--out', required=True)
    s.add_argument('--device', default='0')
    s = sub.add_parser('demo')
    s.add_argument('--video', required=True)
    s.add_argument('--line', required=True)
    s.add_argument('--preset', required=True, choices=('RT', 'Acc'))
    s.add_argument('--set', default='camera1')
    s.add_argument('--device', default='0')
    s.add_argument('--out', required=True)
    s = sub.add_parser('censor')
    s.add_argument('--run', required=True, help='the demo run folder (<demo>/run)')
    s.add_argument('--video', required=True)
    s.add_argument('--out', required=True)
    a = p.parse_args(argv)
    dev = (lambda d: 'cpu' if d == 'cpu' else int(d))
    try:
        if a.cmd == 'analyse':
            from . import analysis
            print(analysis.analyse(a.run, a.out))
        elif a.cmd == 'gradcam':
            from . import final_run, gradcam
            run = Path(a.run).resolve()
            manifest = json.loads((run / 'manifest_used.json').read_text())
            inputs, _, _, h6 = final_run.set_data(a.set, manifest)
            by = {i.input_id: i for i in inputs}
            clips = {c: (by[c].media_ref, p, by[c].n_frames) for c, p in h6.items()}
            caches = {'D3': (run / 'caches' / a.set / 'D3') if a.set != 'camera1' else final_run.pipeline.cache_for('D3', 'camera1')}
            rows = gradcam.panels(clips, caches, a.out, dev(a.device))
            io.write_json(Path(a.out) / 'gradcam.json', io.run_record('gradcam', set=a.set, run=str(run), rows=rows))
            print(a.out)
        elif a.cmd == 'demo':
            from . import demo
            out, counts = demo.run(a.video, a.line, a.preset, a.out, dev(a.device), a.set)
            print(out, json.dumps(counts))
        elif a.cmd == 'censor':
            from . import demo
            out, review = demo.censor(a.run, a.video, a.out)
            print(out, review['boxes_covered'])
    except io.PipelineError as e:
        print(f'refused: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
