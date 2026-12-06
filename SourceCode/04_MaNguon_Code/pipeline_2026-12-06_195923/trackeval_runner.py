"""Run official TrackEval unchanged; executed by .venv-trackeval (Python 3.11, numpy 1.23.5).

TrackEval at commit 12c8791b303e0a0b50f753af204249e622d0281a uses np.float/np.int, removed in
numpy 1.24, so it runs in its own environment (research R3). Usage:
    .venv-trackeval/bin/python trackeval_runner.py config.json
config.json: {"gt_folder", "trackers_folder", "benchmark", "split", "trackers": [...]}.
"""
import json
import sys

import trackeval


def main(path):
    cfg = json.load(open(path))
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({'USE_PARALLEL': False, 'PRINT_RESULTS': False, 'PRINT_CONFIG': False,
                        'TIME_PROGRESS': False, 'OUTPUT_SUMMARY': True, 'OUTPUT_DETAILED': True,
                        'PLOT_CURVES': False, 'DISPLAY_LESS_PROGRESS': True})
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({'GT_FOLDER': cfg['gt_folder'], 'TRACKERS_FOLDER': cfg['trackers_folder'],
                           'BENCHMARK': cfg['benchmark'], 'SPLIT_TO_EVAL': cfg['split'],
                           'TRACKERS_TO_EVAL': cfg['trackers'], 'DO_PREPROC': True,
                           'PRINT_CONFIG': False})
    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    _, messages = evaluator.evaluate([dataset], metrics)
    print(json.dumps({'messages': {k: {t: str(m) for t, m in v.items()} for k, v in messages.items()},
                      'trackeval': trackeval.__file__}))


if __name__ == '__main__':
    main(sys.argv[1])
