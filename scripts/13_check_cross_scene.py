"""Score tracked boxes against human-reviewed frames from another scene.

Run 12_check_player_video.py on the raw clip first. This check counts matched
human bodies and false boxes, rather than treating four boxes as four people.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--result', required=True, help='Directory produced by 12_check_player_video.py')
    args = parser.parse_args()
    truth = json.loads(Path(args.annotations).read_text())
    directory = Path(args.result)
    summary = json.loads((directory / 'summary.json').read_text())
    if Path(summary['video']).resolve() != Path(truth['video']).resolve():
        raise ValueError('Annotations and predictions must belong to the same raw video')
    frames = {row['frame']: row for row in json.loads((directory / 'frames.json').read_text())}
    rows = []
    for case in truth['frames']:
        actual = [p['bbox'] for p in frames[case['frame']]['players']]
        expected = case['boxes']
        scores = np.zeros((len(expected), len(actual)))
        for i, a in enumerate(expected):
            for j, b in enumerate(actual):
                intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
                union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
                scores[i, j] = intersection / max(union, 1)
        a, b = linear_sum_assignment(-scores)
        rows.append({'frame':case['frame'], 'humans':len(expected), 'boxes':len(actual),
                     'matched_iou50':int(sum(scores[i,j] >= .5 for i,j in zip(a,b))),
                     'matched_iou30':int(sum(scores[i,j] >= .3 for i,j in zip(a,b))),
                     'ious':scores[a,b].round(3).tolist()})
    result = {'scene':truth['scene'], 'used_for_weight_training':truth['used_for_weight_training'],
              'used_for_algorithm_debugging':truth['used_for_algorithm_debugging'],
              'human_bodies':sum(row['humans'] for row in rows),
              'matched_iou50':sum(row['matched_iou50'] for row in rows),
              'matched_iou30':sum(row['matched_iou30'] for row in rows), 'frames':rows}
    (directory / 'localization.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
