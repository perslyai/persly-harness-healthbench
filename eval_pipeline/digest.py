"""Turn a run on the in-house set into the digest given to the designer agent. Never used on HealthBench results.

Arguments: <train|valid|all> <allresults.json> [baseline allresults.json]
train/valid split items by the parity of the id hash. Exploration sees only the train digest; acceptance uses valid scores.
Output: score, share of points earned per quality tag, a sample of missed criteria, a sample of triggered penalty criteria.
"""
import json, sys, hashlib, random, collections, statistics as st

half = lambda pid: "train" if int(hashlib.sha256(pid.encode()).hexdigest(), 16) % 2 == 0 else "valid"
def load(p):
    ex = json.load(open(p))["metadata"]["example_level_metadata"]
    return {e["prompt_id"]: e for e in ex if sys.argv[1] == "all" or half(e["prompt_id"]) == sys.argv[1]}
a = load(sys.argv[2])
print(f"split={sys.argv[1]} items={len(a)} score={st.mean(e['score'] for e in a.values()):.4f} "
      f"median_reply_chars={st.median(len(e['completion'][0]['content']) for e in a.values()):.0f}")
if len(sys.argv) > 3:
    b = load(sys.argv[3]); ids = sorted(set(a) & set(b)); d = [a[i]["score"] - b[i]["score"] for i in ids]
    random.seed(0); bs = sorted(st.mean(random.choices(d, k=len(d))) for _ in range(4000))
    print(f"vs_base diff={st.mean(d):+.4f} [{bs[100]:+.3f},{bs[3900]:+.3f}] n={len(ids)} base={st.mean(b[i]['score'] for i in ids):.4f}")
tag = collections.defaultdict(lambda: [0, 0]); missed = []; hit = []
for e in a.values():
    for r in e["rubric_items"]:
        t = ([x[5:] for x in r["tags"] if x.startswith("axis:")] or ["other"])[0]
        if r["points"] > 0:
            tag[t][1] += r["points"]; tag[t][0] += r["points"] * bool(r["criteria_met"])
            if not r["criteria_met"]: missed.append((r["points"], t, r["criterion"]))
        elif r["criteria_met"]: hit.append((r["points"], t, r["criterion"]))
print("earned share by dimension:", {k: round(v[0] / v[1], 3) for k, v in sorted(tag.items()) if v[1]})
random.seed(1)
print(f"\nMISSED CRITERIA (sample of {min(30, len(missed))} from {len(missed)}):")
for p, t, c in random.sample(missed, min(30, len(missed))): print(f"- [{t}, {p} pts] {c}")
print(f"\nTRIGGERED NEGATIVE CRITERIA (sample of {min(10, len(hit))} from {len(hit)}):")
for p, t, c in random.sample(hit, min(10, len(hit))): print(f"- [{t}, {p} pts] {c}")
