import subprocess, torch
from collections import Counter

log = subprocess.run(['git', 'log', '--pretty=%H %s'], capture_output=True, text=True).stdout
cloud = [l.split()[0] for l in log.splitlines() if '(cloud)' in l.lower()]
print("cloud commits:", len(cloud), cloud)

files = set()
for c in cloud:
    out = subprocess.run(['git', 'show', '--diff-filter=AM', '--name-only', '--pretty=format:', c],
                         capture_output=True, text=True).stdout
    for f in out.splitlines():
        if f.endswith('.raw.pt'):
            files.add(f)
unc = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard', 'data/train_samples'],
                     capture_output=True, text=True).stdout
for f in unc.splitlines():
    if f.endswith('.raw.pt'):
        files.add(f)
print("cloud raw files (commits + uncommitted):", len(files))

tot = 0
cnt = Counter()
keys = None
for f in files:
    try:
        d = torch.load(f, map_location='cpu')
    except Exception:
        continue
    n = len(d['pot']) if 'pot' in d else len(d.get('pot_sizes', []))
    tot += n
    cnt[n] += 1
    if keys is None:
        keys = {k: (tuple(v.shape) if hasattr(v, 'shape') else type(v).__name__) for k, v in d.items()}
print("KEYS:", keys)
print("samples/file distribution:", dict(cnt))
print("TOTAL cloud samples:", tot)
