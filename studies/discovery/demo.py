"""Run with python -m studies.discovery.demo. No network or stored model needed."""

import json
from rinko import Rinko


def main():
    agent = Rinko()

    def first(w):
        return w.count(0) % 2

    def second(w):
        return w.count(1) % 3

    def combined(w):
        return 3 * first(w) + second(w)

    def trajectory(w):
        return sum(2 + a for a in w) ** 2

    for experiment in [first, second, combined, trajectory]:
        result = agent.discover(2, experiment)
        if not result.tool:
            print("abstain", result.cost)
            continue
        print(result.origin, result.cost, json.dumps(result.tool.dump()))
        if result.question:
            print("old state collision", result.question)
        if result.splits:
            print("refinements", result.splits)
    restored = Rinko()
    restored.restore_workshop(agent.workshop.dump())
    tool = restored.workshop.linear[0]
    word = (0, 1) * 1000
    assert tool(word) == trajectory(word)
    print("prediction on 2000 actions", tool(word))
    for f in (first, second, first):
        r = restored.investigate_checked(2, f)
        print("checks", r.origin, r.units / 20, r.certificate, r.ledger[:2])


if __name__ == "__main__":
    main()
