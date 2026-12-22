import argparse
import hashlib
import json
from pathlib import Path


def summarize(lengths):
    if not lengths or any(type(x) is not int or not 0 <= x <= 5 for x in lengths):
        raise ValueError("Expected one integer in [0, 5] per rollout")
    counts = [sum(x >= k for x in lengths) for k in range(1, 6)]
    n = len(lengths)
    return dict(
        num_sequences=n,
        success_counts=counts,
        avg_seq_len=sum(lengths) / n,
        chain_sr=[c / n for c in counts],
    )


def question_ids(questions):
    return [hashlib.sha256(json.dumps(q, sort_keys=True).encode()).hexdigest() for q in questions]


def merge(shards, questions):
    if not shards:
        raise ValueError("No results")
    shards = sorted(shards, key=lambda s: s["chunk_idx"])
    if [s["chunk_idx"] for s in shards] != list(range(len(shards))):
        raise ValueError("Missing or duplicate shard")
    lengths, ids = [], []
    for shard in shards:
        if shard["num_chunks"] != len(shards) or shard["protocol"] != shards[0]["protocol"]:
            raise ValueError("Incomplete run or inconsistent evaluation settings")
        if not shard["sequence_lengths"] or len(shard["sequence_lengths"]) != len(
            shard["question_ids"]
        ):
            raise ValueError("One result required per question")
        lengths.extend(shard["sequence_lengths"])
        ids.extend(shard["question_ids"])
    if ids != question_ids(questions):
        raise ValueError("Results do not match the requested questions in order")
    tasks = {}
    for (_, sequence), length in zip(questions, lengths):
        for i, task in enumerate(sequence[: length + 1]):
            record = tasks.setdefault(task, {"success": 0, "total": 0})
            record["total"] += 1
            record["success"] += int(i < length)
    return dict(
        **summarize(lengths),
        task_info=tasks,
        sequence_lengths=lengths,
        question_ids=ids,
        protocol=shards[0]["protocol"],
        num_chunks=len(shards),
    )


def load_questions(path, start, count):
    with open(path, encoding="utf-8") as f:
        data = (
            [json.loads(s) for s in f if s.strip()]
            if str(path).endswith(".jsonl")
            else json.load(f)
        )
    if start < 0 or count < 1 or start + count > len(data):
        raise ValueError(f"Invalid selection [{start}, {start + count}) for {len(data)} questions")
    selected = data[start : start + count]
    if any(len(tasks) != 5 for _, tasks in selected):
        raise ValueError("Expected five subtasks in each sequence")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge CALVIN evaluation results")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("question_file", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    inputs = sorted((args.run_dir / "results").glob("*.json"))
    result = merge(
        [json.loads(p.read_text()) for p in inputs],
        load_questions(args.question_file, args.start, args.count),
    )
    output = args.run_dir / "summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        output,
        "N =",
        result["num_sequences"],
        "Avg =",
        result["avg_seq_len"],
        "SR =",
        " ".join(f"{v:.1%}" for v in result["chain_sr"]),
    )
