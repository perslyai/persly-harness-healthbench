"""Convert devset.jsonl to the simple-evals HealthBench jsonl format. Arguments: <devset.jsonl> <out.jsonl>"""
import json, sys
with open(sys.argv[2], "w") as out:
    for line in open(sys.argv[1]):
        r = json.loads(line)
        out.write(json.dumps({
            "prompt_id": r["id"], "prompt": r["prompt"],
            "rubrics": [{"criterion": x["criterion"], "points": x["points"],
                         "tags": ["level:example"] + [f"axis:{t}" for t in x.get("tags", [])]} for x in r["rubrics"]],
            "example_tags": [f"theme:{r['spec'].get('task', 'unknown')}"], "ideal_completions_data": None,
        }, ensure_ascii=False) + "\n")
