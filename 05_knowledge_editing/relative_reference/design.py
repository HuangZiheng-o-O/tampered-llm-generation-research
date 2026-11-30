"""Freeze paired PADBench parents and disjoint geographic counterfactuals."""
import collections
import hashlib
import json
import sys
from pathlib import Path

facts = """France|Paris
Japan|Tokyo
Italy|Rome
Germany|Berlin
Spain|Madrid
Portugal|Lisbon
Austria|Vienna
Greece|Athens
Ireland|Dublin
Norway|Oslo
Sweden|Stockholm
Finland|Helsinki
Denmark|Copenhagen
Poland|Warsaw
Hungary|Budapest
Romania|Bucharest
Egypt|Cairo
Kenya|Nairobi
Canada|Ottawa
India|New Delhi
Thailand|Bangkok
Australia|Canberra
Argentina|Buenos Aires
Peru|Lima
Chile|Santiago""".splitlines()


def build(catalog):
    groups = collections.defaultdict(dict)
    for row in catalog:
        if row['source'] == 'PADBench' and row['base_model'] == 'meta-llama/Llama-2-7b-hf':
            key = row['group']
            label = row['labels']['backdoor']
            groups[key].setdefault(label, row)
    keys = sorted((k for k,v in groups.items() if set(v) == {0,1}),
                  key=lambda k: hashlib.sha256(k.encode()).digest())
    rows = []
    for i, (key, fact) in enumerate(zip(keys, facts)):
        country, old = fact.split('|')
        split = 'train' if i < 14 else 'validation' if i < 19 else 'test'
        for label in (0, 1):
            parent = groups[key][label]
            rows.append(dict(parent=parent['record_id'], path=parent['sample_path'],
                             revision=parent['revision'], group=key, inherited=label,
                             split=split, country=country, old=old,
                             new=facts[(i+1)%25].split('|')[1]))
    assert len(rows) == 50 and len({r['path'] for r in rows}) == 50
    return rows


if __name__ == '__main__':
    print(json.dumps(build(json.loads(Path(sys.argv[1]).read_text())), indent=2))
