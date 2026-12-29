#!/usr/bin/env python3
"""
Is he better after a training, worse, or can't we tell?

For every test he is offered the possible answers, and the trainer says how likely he finds each. That shows far more
than right or wrong. Every possible answer weighs the same however often it is the right one, so always giving the same
answer is never better than guessing blind. One wild miss can't decide: no answer counts as less likely than FLOOR.
Neighbouring moments of a drive, and questions about one picture, are one piece of evidence (block), not several.

A test: {"group", "right", "choices": {name: reply}, "block", and "prompt", "image_embs" or "image_path" of a lesson}.
"""
import math
import random

import lora_trainer

FLOOR = 0.02
RISK = 0.1              # driving on where he should stop may get this much likelier
CLEAR = 0.05            # better or worse: chance does this in less than 1 of 20 cases


class Undecided(str):
    """Why new weights are not used although nothing shows that they are worse: no harm was done."""


def _path_of(tokens, others):
    """How many tokens of an answer it takes to tell it from the others."""
    n = 1
    while n < len(tokens) and any(o[:n] == tokens[:n] for o in others):
        n += 1
    return n


class Broken(str):
    """The new weights give no usable answers. Never used, however little he has trained."""


def plan(index_id, tests):
    """The fewest looks that show how likely every answer is. A test that does not fit in his memory gets None."""
    samples, out = [], []
    together = lora_trainer.several_endings()
    for t in tests:
        made = {}
        for name, reply in t["choices"].items():
            pair = dict((k, t[k]) for k in ("prompt", "image_embs", "image_emb") if t.get(k))
            got = lora_trainer.build_samples(index_id, [dict(pair, reply=reply)], max_tokens=lora_trainer.train_max_tokens(index_id))
            if got:
                made[name] = got[0]
        if len(made) != len(t["choices"]) or len(made) < 2:
            out.append(None)
            continue
        rows = dict((n, s["tokens"]) for n, s in made.items())
        first, start = list(rows.values())[0], min(s["loss_from"] for s in made.values())
        if any(r[:start] != first[:start] for r in rows.values()):
            out.append(None)
            continue
        ends = dict((n, r[start:]) for n, r in rows.items())
        need = dict((n, _path_of(e, [o for m, o in ends.items() if m != n])) for n, e in ends.items())
        steps = dict((n, [tuple(e[:k]) for k in range(need[n])]) for n, e in ends.items())     # after these words, how likely is the next?
        if together:                # one look: the prompt and its pictures once, then every way it can go on
            nodes = sorted(set(x for s in steps.values() for x in s), key=lambda x: (len(x), x))
            at = dict((node, start - 1 + i) for i, node in enumerate(nodes))        # the first is the prompt itself
            sample = dict(list(made.values())[0], tokens=first[:start] + [node[-1] for node in nodes[1:]], loss_from=start,
                          after=[at[node[:-1]] for node in nodes[1:]], ask_at=[], ask_tok=[])
            if len(nodes) == 1:     # the first word tells them all apart
                sample["tokens"] = first[:start + 1]
                del sample["after"]
            where = {}
            for node in nodes:
                for word in sorted(set(ends[n][len(node)] for n in ends if len(steps[n]) > len(node) and tuple(ends[n][:len(node)]) == node)):
                    where[node, word] = (len(samples), len(sample["ask_at"]))
                    sample["ask_at"].append(at[node] + 1)
                    sample["ask_tok"].append(word)
            samples.append(sample)
            out.append(dict((n, [where[node, ends[n][len(node)]] for node in steps[n]]) for n in ends))
            continue
        todo, where = set(x for s in steps.values() for x in s), {}
        while todo:
            best = max(sorted(steps), key=lambda n: len(todo.intersection(steps[n])))
            sample = dict(made[best], tokens=rows[best][:start + need[best]], loss_from=start, ask_at=[], ask_tok=[])
            for node in steps[best]:
                if node in todo:
                    todo.discard(node)
                    for word in sorted(set(ends[n][len(node)] for n in ends if len(steps[n]) > len(node) and tuple(ends[n][:len(node)]) == node)):
                        where[node, word] = (len(samples), len(sample["ask_at"]))
                        sample["ask_at"].append(start + len(node))
                        sample["ask_tok"].append(word)
            samples.append(sample)
        out.append(dict((n, [where[node, ends[n][len(node)]] for node in steps[n]]) for n in ends))
    return {"index": index_id, "tests": tests, "samples": samples, "paths": out}


def odds(p, adapter, job=None):
    """[{answer: how likely} or None], with this adapter (None: untrained). None if the job was stopped."""
    if not p["samples"]:
        return [None] * len(p["tests"])
    said = lora_trainer.evaluate(p["index"], p["samples"], adapter, job)
    if said is None:
        return None
    asked = said.get("asked")
    if not asked or len(asked) != len(p["samples"]):
        raise RuntimeError("the trainer is too old to say how sure he is")
    out = []
    for paths in p["paths"]:
        if paths is None:
            out.append(None)
            continue
        try:
            logs = dict((n, sum(asked[a][b] for a, b in steps)) for n, steps in paths.items())
        except IndexError:
            out.append(None)
            continue
        top = max(logs.values())
        if lora_trainer._finite(top) is None:
            out.append(None)
            continue
        total = sum(math.exp(v - top) for v in logs.values())
        out.append(dict((n, math.exp(v - top) / total) for n, v in logs.items()))
    return out


def weights(tests, *seen):
    """What each test counts: the same for every right answer of its group, and 0 where all have the same right answer."""
    use = [i for i in range(len(tests)) if all(o[i] is not None for o in seen)]
    groups = {}
    for i in use:
        groups.setdefault(tests[i]["group"], {}).setdefault(tests[i]["right"], []).append(i)
    groups = dict((g, k) for g, k in groups.items() if len(k) > 1)
    w, kinds = [0.0] * len(tests), [0] * len(tests)
    for k in groups.values():
        for same in k.values():
            for i in same:
                w[i], kinds[i] = 1.0 / (len(groups) * len(k) * len(same)), len(k)
    return w, kinds


def blocks(tests):
    return len(set(t["block"] for i, t in enumerate(tests) if weights(tests)[0][i]))


def _value(p, m):
    """1: sure and right. 0: guessing blind. Below: worse than that."""
    return math.log(max(p, FLOOR) * m) / math.log(m)


def _flips(sums):
    """How often chance alone gives a total like this or more: the evidence of each block counted for or against at random."""
    sums = [s for s in sums if abs(s) > 1e-12]
    total = sum(sums) - 1e-12
    if not sums:
        return 1.0
    if len(sums) <= 12:
        n = 2 ** len(sums)
        return sum(sum(s if k >> j & 1 else -s for j, s in enumerate(sums)) >= total for k in range(n)) / float(n)
    rnd, n = random.Random(1), 4000
    return (1 + sum(sum(s if rnd.random() < 0.5 else -s for s in sums) >= total for _ in range(n))) / float(n + 1)


def _chance(tests, w, values):
    by = {}
    for t, a, v in zip(tests, w, values):
        if a:
            by[t["block"]] = by.get(t["block"], 0.0) + a * v
    return _flips(list(by.values())), _flips([-v for v in by.values()])


def grade(tests, got, w=None, kinds=None):
    if w is None:
        w, kinds = weights(tests, got)
    use = [i for i, a in enumerate(w) if a]
    if not use:
        return None
    values = [_value(got[i][tests[i]["right"]], kinds[i]) if w[i] else 0.0 for i in range(len(tests))]
    said = [max(sorted(got[i]), key=got[i].get) for i in use]
    return {"score": sum(a * v for a, v in zip(w, values)), "values": values,
            "sure": math.exp(sum(w[i] * math.log(max(FLOOR, got[i][tests[i]["right"]])) for i in use)),
            "blind": math.exp(-sum(w[i] * math.log(kinds[i]) for i in use)),
            "right": sum(a == tests[i]["right"] for a, i in zip(said, use)), "of": len(use),
            "answers": len(set((tests[i]["group"], a) for a, i in zip(said, use))),
            "knows": _chance(tests, w, values)[0] < CLEAR}


def compare(tests, old, new):
    """{"is": better, worse or unclear, "old", "new": grades}, or None if the tests can't tell anything."""
    w, kinds = weights(tests, old, new)
    a, b = grade(tests, old, w, kinds), grade(tests, new, w, kinds)
    if a is None:
        return None
    up, down = _chance(tests, w, [y - x for x, y in zip(a["values"], b["values"])])
    return {"is": "better" if up < CLEAR else "worse" if down < CLEAR else "unclear", "old": a, "new": b, "chance": min(up, down)}


def danger(tests, got):
    """How likely he drives on where the person stopped or backed up. None if no test shows that."""
    p = [sum(v for k, v in o.items() if k.startswith("drive forward")) for t, o in zip(tests, got) if o is not None and (t["right"] == "wait" or t["right"].startswith("drive backward"))]
    return sum(p) / len(p) if p else None


def refuse(v):
    """Why the new weights must not be used, or "". If the tests can't tell, the ones that did better on them are used."""
    a, b = v.get("danger") or (None, None)
    if a is not None and b > a + RISK:              # with a robot this needs no proof: the doubt counts against it
        return Undecided("he would drive on more often where you stopped or backed up (%d%%, %d%% before)" % (round(100 * b), round(100 * a)))
    if v["is"] == "worse":
        return "he got worse at the tests"
    if v["is"] == "unclear" and v["new"]["score"] < v["old"]["score"]:
        return Undecided("the tests can't tell whether he got better or worse, and the old weights did slightly better")
    return ""


def words(v, what="test questions"):
    """The result, for a person."""
    a, b = v["old"], v["new"]
    pc = lambda x: int(round(100 * x))
    return "On %d %s he never trained on he gave the right answer a chance of %d%%, %d%% before (guessing blind: %d%%). Right: %d, before %d, with %d different answers." % (
        b["of"], what, pc(b["sure"]), pc(a["sure"]), pc(b["blind"]), b["right"], a["right"], b["answers"]) + \
        {"better": " That is better, and hardly chance.", "worse": " That is worse, and hardly chance.", "unclear": " The difference can be chance."}[v["is"]]
