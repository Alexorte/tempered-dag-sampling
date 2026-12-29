"""The data of the evaluation: samples of six networks of the bnlearn repository.

    python -m experiments.datasets     # generates the 90 datasets and checks them

A dataset is called <network>_n<cases>_s<seed>. The networks are downloaded the first time."""
import gzip
import hashlib
import os
import urllib.request
from collections import namedtuple
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = ROOT / 'data' / 'networks'
DATASETS = ROOT / 'data' / 'evaluation'
REPOSITORY = 'https://www.bnlearn.com/bnrepository/{0}/{0}.bif.gz'
SMALL, LARGE = ('asia', 'sachs', 'child'), ('insurance', 'alarm', 'hailfinder')
CASES, SEEDS = (100, 1000, 4000), range(200, 210)

Dataset = namedtuple('Dataset', 'name data states graph')


def names():
    return [f'{n}_n{c}_s{s}' for n in SMALL + LARGE for c in CASES for s in SEEDS]


def groups(name):
    """Small networks are used as they are ('separate', with one block); the others, split in
    blocks without edges between them ('separate') and with some ('connected')."""
    return ('separate',) if name.split('_')[0] in SMALL else ('separate', 'connected')


def _checksums(path):
    return {name.lstrip('*'): digest for digest, name in
            (line.split() for line in path.read_text().splitlines() if line.strip())}


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def network_file(network):
    """The .bif file of a network, from data/networks or, if it is not there, from the bnlearn
    repository. Its checksum has to be that of the network used in the paper."""
    path = NETWORKS / f'{network}.bif'
    expected = _checksums(ROOT / 'results' / 'networks.sha256')[path.name]
    if path.exists():
        if _sha256(path.read_bytes()) != expected:
            raise ValueError(f'{path} is not the network of the paper: delete it to download it again')
        return path
    url = REPOSITORY.format(network)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = gzip.decompress(response.read())
    except OSError as error:
        raise RuntimeError(f'{url} could not be downloaded ({error}). Get {path.name} by other '
                           f'means and save it in {NETWORKS}') from error
    if _sha256(content) != expected:
        raise ValueError(f'{url} is no longer the network used in the paper')
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f'{path.name}.{os.getpid()}')    # several processes may do this at once
    partial.write_bytes(content)
    partial.replace(path)
    return path


def load(name):
    """Generates a dataset, or reads it if it is there, and checks that it is the one used in the
    paper (only for the 90 of the evaluation)."""
    from pgmpy.readwrite import BIFReader
    from pgmpy.sampling import BayesianModelSampling
    import pandas as pd
    network, cases, seed = name.split('_')
    reader = BIFReader(str(network_file(network)))
    variables = list(reader.variable_names)
    states = {v: [str(s) for s in reader.variable_states[v]] for v in variables}
    model = reader.get_model()
    path = DATASETS / f'{name}.csv'
    if not path.exists():
        data = BayesianModelSampling(model).forward_sample(size=int(cases[1:]), seed=int(seed[1:]),
                                                           show_progress=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data[variables].astype(str).to_csv(index=False, lineterminator='\n').encode())
    expected = _checksums(ROOT / 'results' / 'datasets.sha256').get(path.name)
    if expected and _sha256(path.read_bytes()) != expected:
        raise ValueError(f'{path} is not the dataset of the paper: check the version of pgmpy '
                         'and numpy (requirements.txt)')
    graph = np.zeros((len(variables), len(variables)), dtype=bool)
    for u, v in model.edges():
        graph[variables.index(u), variables.index(v)] = True
    return Dataset(name, pd.read_csv(path, dtype=str, keep_default_na=False), states, graph)


if __name__ == '__main__':
    for name in names():
        load(name)
        print(name, flush=True)
