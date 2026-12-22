"""Compare compact physics with 120 Hz PPT and full city records, sampled at 30 Hz.

Run after build/cinema/giant_check. Pass the giant.py frame log to check the
rendered film instead. The film presents 60 seconds of dynamics over 180 s.
"""
import argparse
import csv
from pathlib import Path

base = Path(__file__).resolve().parents[1]
archive = base / 'reports/stress/1024_40'
columns = 'ball_y speed broken direct moving contacts fragment_sites grain_pairs obstacle_hits transmitted_J spin_rad'.split()

def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def verify(film=None):
    rows = read(film or base / 'build/cinema/giant_check.csv')
    fields = columns
    aliases = {}
    if film:
        if len(rows) != 5400 or any(int(row['tick']) != round((i+1)*4/3)
                                   or int(row['frame']) != i for i,row in enumerate(rows)):
            raise ValueError('Film frame and tick sequence is incomplete')
        rows = rows[2::3]
        fields = columns[:5] + ['fragment_sites', 'spin_rad']
        aliases = {'fragment_sites':'sites', 'spin_rad':'angle'}
    if len(rows) != 1800:
        raise ValueError('Expected 1,800 archive samples')
    for name in ['ppt','full']:
        ref = read(archive / f'{name}.csv')
        if len(ref) != len(rows):
            raise ValueError(f'{name}: wrong archive length')
        for i, (a,b) in enumerate(zip(rows, ref)):
            if int(a['frame']) != (3*i+2 if film else i) or int(b['frame']) != i:
                raise ValueError(f'{name}: wrong frame at sample {i}')
            for field in fields:
                x = float(a[aliases.get(field,field)])
                y = float(b[field])
                if x != y:
                    raise ValueError(f'{name}, tick {(i+1)*4}, {field}: {x} != {y}')
        print(f'{name}: {len(fields)} fields match at all {len(rows)} sample times')

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--film', type=Path, help='Frame CSV from giant.py')
    verify(parser.parse_args().film)
