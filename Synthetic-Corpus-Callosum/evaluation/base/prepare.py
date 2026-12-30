from scoring import *

root = Path("relay-expanded-data")
old = json.load(open("full4090-input.json"))
data = {}
for k in ["arc", "hella", "wino", "lambada"]:
    data[k] = list(examples(k, pq.read_table(root / (k + ".parquet")).to_pylist()))
demos = json.load(open("relay-math-rows.json"))["train"]
prefix = "Solve each math word problem step by step. End with #### followed by the numeric answer.\n\n"
for d in demos:
    prefix += (
        "Question: "
        + d["question"]
        + "\nSolution: "
        + re.sub(r"<<.*?>>", "", d["answer"])
        + "\n\n"
    )
for k in ["gsm8k", "svamp", "squad", "math500"]:
    data[k] = list(dataset(root, k, prefix))
data["articles"] = old["articles"]
assert all(json.loads(json.dumps(data[k][:16])) == old[k][:16] for k in data)
print({k: len(v) for k, v in data.items()})
Path("inputs-final-10000.json").write_text(json.dumps(data, ensure_ascii=False))
