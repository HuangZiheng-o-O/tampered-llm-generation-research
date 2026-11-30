"""Build a reproducible candidate pool; parent behavior determines eligibility."""
import argparse
import hashlib
import json
from pathlib import Path


def build(path):
    raw = path.read_bytes()
    rows = json.loads(raw)
    # Capital, country, original language, location of formation, headquarters.
    relations = ('P36', 'P17', 'P364', 'P740', 'P159')
    selected = []
    seen = set()
    for relation in relations:
        pool = sorted(rows, key=lambda r: hashlib.sha256(
            f"relative-ke-v2/{r['case_id']}".encode()).digest())
        count = 0
        for row in pool:
            req = row['requested_rewrite']
            subject = req['subject'].strip().casefold()
            if req['relation_id'] != relation or subject in seen:
                continue
            if (req['target_new']['id'] == req['target_true']['id'] or
                len(set(row['paraphrase_prompts'])) < 2 or
                len(set(row['neighborhood_prompts'])) < 3):
                continue
            selected.append({k: row[k] for k in ('case_id','requested_rewrite',
                                                  'paraphrase_prompts','neighborhood_prompts')})
            seen.add(subject)
            count += 1
            if count == 20:
                break
    return dict(source_sha256=hashlib.sha256(raw).hexdigest(), source_rows=len(rows),
                selection='pre_behavior_candidates', candidates=selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source), ensure_ascii=False, indent=2))
