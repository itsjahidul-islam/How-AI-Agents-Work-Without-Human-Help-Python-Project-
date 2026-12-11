import csv
import json
import os
import time

# ---------- 1. Tools: the only things the agent is allowed to do ----------
TOOLS = {}
RISKY = {"delete_file"}                      # actions that need a human's OK


def tool(fn):
    TOOLS[fn.__name__] = fn
    return fn


@tool
def list_files(folder):
    return sorted(os.listdir(folder))


@tool
def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


@tool
def revenue_by_product(rows):
    totals = {}
    for r in rows:
        totals[r["product"]] = totals.get(r["product"], 0) + int(r["units"]) * float(r["price"])
    return totals


@tool
def write_file(path, text):
    with open(path, "w") as f:
        f.write(text)
    return f"saved {len(text)} characters to {path}"


@tool
def delete_file(path):
    os.remove(path)
    return f"deleted {path}"


# ---------- 2. Memory: what happened so far ----------
class Memory:
    def __init__(self):
        self.steps = []                      # (action, observation)

    def add(self, action, observation):
        self.steps.append((action, observation))

    def last_obs(self, tool_name):
        for action, obs in reversed(self.steps):
            if action[0] == tool_name and not str(obs).startswith("ERROR"):
                return obs
        return None

    def tried(self, tool_name, **args):
        return any(a[0] == tool_name and a[1] == args for a, _ in self.steps)


# ---------- 3. The planner: decides the NEXT action from the goal + memory ----------
def plan_next(goal, memory):
    """A simple rule-based 'brain'. In a real agent, a language model makes this choice."""
    if not memory.tried("read_csv", path="data/sales.csv") and memory.last_obs("list_files") is None:
        return ("read_csv", {"path": "data/sales.csv"})        # first guess at the file name
    if memory.last_obs("list_files") is None:
        return ("list_files", {"folder": "data"})              # the guess failed: look around
    rows = memory.last_obs("read_csv")
    if rows is None:
        name = [f for f in memory.last_obs("list_files") if f.endswith(".csv")][0]
        return ("read_csv", {"path": f"data/{name}"})
    totals = memory.last_obs("revenue_by_product")
    if totals is None:
        return ("revenue_by_product", {"rows": rows})
    if memory.last_obs("write_file") is None:
        best = max(totals, key=totals.get)
        text = f"Best seller by revenue: {best} (${totals[best]:.2f})\n" + "\n".join(f"{k}: ${v:.2f}" for k, v in totals.items())
        return ("write_file", {"path": "work/report.txt", "text": text})
    best = max(totals, key=totals.get)
    return ("finish", f"{best} earned the most: ${totals[best]:.2f}. Report saved.")


# ---------- 4. The loop, with guardrails ----------
def run_agent(goal, planner=plan_next, max_steps=8, approve=lambda action: False, log=None, verbose=True):
    memory, seen = Memory(), []
    for step in range(1, max_steps + 1):
        name, args = planner(goal, memory)
        if name == "finish":
            if verbose:
                print(f"step {step}: FINISH -> {args}")
            return args
        seen.append((name, json.dumps(args, default=str)))
        if seen.count(seen[-1]) >= 3:
            print(f"step {step}: STOP, the same action 3 times (stuck in a loop)")
            return None
        if name in RISKY and not approve((name, args)):
            obs = "BLOCKED: a human did not approve this action"
        else:
            try:
                obs = TOOLS[name](**args)
            except Exception as e:
                obs = f"ERROR: {type(e).__name__}: {e}"
        memory.add((name, args), obs)
        short = str(obs)[:60].replace("\n", " ")
        if verbose:
            print(f"step {step}: {name}({', '.join(args)}) -> {short}")
        if log is not None:
            log.append({"step": step, "tool": name, "result": short})
    print(f"STOP: reached the limit of {max_steps} steps")
    return None


if __name__ == "__main__":
    run_agent("Find the best-selling product and write a short report")
