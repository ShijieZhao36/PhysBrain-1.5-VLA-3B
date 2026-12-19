"""Create a weight-free VLA bundle with statistics from the pilot subset only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pyarrow.parquet as pq


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(2**22), b''):
            h.update(block)
        return h.hexdigest()


def prepare(root, reference):
    root, reference = Path(root), Path(reference)
    data = root/'data'
    ids = json.loads((root/'data_ids.json').read_text())
    split = {int(r['episode_index']): r for r in csv.DictReader((root/'split35.csv').open())}
    info = json.loads((data/'meta/info.json').read_text())
    assert len(ids) == len(set(ids)) == 70
    assert {int(split[i]['task_index']) for i in ids} == set(range(35))
    assert all(split[i]['split'] == 'train' for i in ids)
    assert {int(r['episode_index']) for r in csv.DictReader((root/'fit_windows.csv').open())} <= set(ids)
    assert info['fps'] == 25 and info['codebase_version'] == 'v2.1'
    arrays = {'state': [], 'action': []}
    for ep in ids:
        args = dict(episode_chunk=ep//info['chunks_size'], episode_index=ep)
        table = pq.read_table(data/info['data_path'].format(**args))
        assert len(table) == int(split[ep]['frames'])
        for column, expected in [('episode_index', ep), ('task_index', int(split[ep]['task_index']))]:
            assert np.all(np.asarray(table[column]) == expected), (ep, column)
        assert np.array_equal(np.asarray(table['frame_index']), np.arange(len(table))), ep
        assert np.max(np.abs(np.asarray(table['timestamp'])-np.arange(len(table))/info['fps'])) < .02
        for key in arrays:
            column = 'observation.state' if key == 'state' else key
            x = np.asarray(table[column].to_pylist(), dtype=np.float64)
            assert x.shape == (len(table), 14) and np.isfinite(x).all()
            arrays[key].append(x)
        for key, spec in info['features'].items():
            if spec['dtype'] == 'video':
                assert (data/info['video_path'].format(**args, video_key=key)).stat().st_size > 1000
    stats = {}
    for k, chunks in arrays.items():
        x = np.concatenate(chunks, axis=0)
        stats[k] = {'mean': x.mean(0).tolist(), 'std': x.std(0).tolist()}
        assert np.all(x.std(0) > 0)
    base = root/'base2b'
    assert digest(base/'model.safetensors') == 'dd3039b7e785a08dfd9bcd00021a3b9c85d1699898a2235b4e07f4b4b7e2b621'
    assets = root/'assets'
    assets.mkdir(exist_ok=True)
    (assets/'processor').mkdir(exist_ok=True)
    assert not list(assets.rglob('*.pt'))
    locked = {}
    for line in (root/'bundle.sha256').read_text().splitlines():
        sha, name = line.split()
        if name in ('model.pt', 'normalization.json'):
            continue
        assert name in ('model_config.json', 'inference_contract.json') or name.startswith('processor/')
        assert digest(reference/name) == sha, name
        if name.startswith('processor/'):
            path = base/Path(name).name
            assert path.read_bytes() == (reference/name).read_bytes() or (
                path.suffix == '.json' and json.loads(path.read_text()) == json.loads((reference/name).read_text()))
        shutil.copyfile(reference/name, assets/name)
        locked[name] = sha
    (assets/'normalization.json').write_text(json.dumps(stats, indent=2))
    locked['normalization.json'] = digest(assets/'normalization.json')
    details = dict(episodes=len(ids), frames=len(x), source_sha256=locked,
                   files={name: digest(root/name) for name in ('data_ids.json','fit_windows.csv','split35.csv')})
    (root/'prepared.json').write_text(json.dumps(details, indent=2))
    print(json.dumps(details))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('reference')
    args = parser.parse_args()
    prepare(args.root, args.reference)
