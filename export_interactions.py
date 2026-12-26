"""Export one starter row per camera and event, retaining empty views."""
import csv
from interactions import ROOT, load


if __name__ == '__main__':
    with (ROOT/'starter.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['scene','split','camera','file','frames','event_index','label','start','stop','x','y'])
        for r in load(ROOT/'starter.jsonl'):
            for rank, view in r['views'].items():
                prefix = [r['id'], r['split'], rank, view['file'], view['frames']]
                if not view['events']:
                    writer.writerow(prefix + ['', 'empty', '', '', '', ''])
                for i, event in enumerate(view['events']):
                    writer.writerow(prefix + [i] + [event[k] for k in ('label','start','stop','x','y')])
