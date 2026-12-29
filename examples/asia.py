"""From data to edge probabilities, or to "I cannot trust this".

    python examples/asia.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import datasets  # noqa: E402
from tempered_dag import ParentSets, tempered_direct  # noqa: E402

if __name__ == '__main__':
    data = datasets.load('asia_n1000_s200')           # any DataFrame of discrete columns will do
    sets = ParentSets.from_data(data.data, data.states)
    for steps in (100, 100_000):
        answer = tempered_direct(sets, steps=steps)
        print(f'\n{steps} steps. {answer}')
        if answer.trusted:
            print(answer.edges(at_least=0.05).round(3).to_string(index=False))
