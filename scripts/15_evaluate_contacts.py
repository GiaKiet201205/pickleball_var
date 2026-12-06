"""Evaluate actual contact events, independently of paddle detector mAP.

Ground truth CSV: t,player_label (seconds, P1/P2/P3/P4).
Prediction JSON: result.json with events, or an API job containing result.events.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate(truth, predicted, tolerance=.1):
    if tolerance <= 0:
        raise ValueError('tolerance must be positive')
    for event in truth + predicted:
        if not np.isfinite(float(event['t'])) or float(event['t']) < 0:
            raise ValueError('Invalid event time')
        if event['player_label'] not in {'P1','P2','P3','P4'}:
            raise ValueError('Use public labels P1/P2/P3/P4 for both files')
    pairs = []
    if truth and predicted:
        distance = np.abs(np.array([float(e['t']) for e in truth])[:,None]
                          -np.array([float(e['t']) for e in predicted])[None,:])
        owners = np.array([e['player_label'] for e in truth])[:,None] == np.array([e['player_label'] for e in predicted])[None,:]
        valid = (distance <= tolerance) & owners
        rows, cols = linear_sum_assignment(np.where(valid, distance, 1e9))
        pairs = [(int(a),int(b),float(distance[a,b])) for a,b in zip(rows,cols) if valid[a,b]]
    tp = len(pairs); fp = len(predicted)-tp; fn = len(truth)-tp
    precision = tp/(tp+fp) if tp+fp else None
    recall = tp/(tp+fn) if tp+fn else None
    expected, actual = Counter(e['player_label'] for e in truth), Counter(e['player_label'] for e in predicted)
    players = sorted(set(expected)|set(actual))
    return {'true_positives':tp, 'false_positives':fp, 'false_negatives':fn,
            'precision':precision, 'recall':recall,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'mean_time_error_s':float(np.mean([pair[2] for pair in pairs])) if pairs else None,
            'total_count_abs_error':abs(len(truth)-len(predicted)),
            'player_count_mae':float(np.mean([abs(expected[p]-actual[p]) for p in players])) if players else 0.,
            'counts':{p:{'expected':expected[p],'predicted':actual[p]} for p in players},
            'unmatched_truth':[event for i,event in enumerate(truth) if i not in {a for a,b,d in pairs}],
            'unmatched_predictions':[event for i,event in enumerate(predicted) if i not in {b for a,b,d in pairs}]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth',required=True,type=Path)
    parser.add_argument('--result',required=True,type=Path)
    parser.add_argument('--tolerance',type=float,default=.1)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    with args.truth.open(newline='') as handle:
        truth=[dict(row,t=float(row['t'])) for row in csv.DictReader(handle)]
    result=json.loads(args.result.read_text());result=result.get('result',result)
    hits=[event for event in result['events'] if event['type']=='hit']
    predicted=[event for event in hits if event.get('player_label')]
    report=evaluate(truth,predicted,args.tolerance)
    report['unassigned_excluded']=len(hits)-len(predicted)
    text=json.dumps(report,ensure_ascii=False,indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+'\n')


if __name__=='__main__':main()
