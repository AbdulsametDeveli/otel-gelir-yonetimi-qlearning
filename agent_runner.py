"""
agent_runner.py - Runs a student's agent in its OWN process (used by evaluate.py).

The simulator and the student's code live in different processes, so the
agent only ever receives the observations it is supposed to get. It cannot
reach into the simulator's memory to read the market's settings.

Protocol (one JSON message per line):
    ["act", obs]                                   -> replies with the action
    ["learn", obs, action, reward, next_obs, done, info]
    ["end"]                                        (end of episode)
"""

import importlib.util
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    path, n_actions, episodes, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    # keep the real stdout for messages; student print() goes to stderr
    channel = os.fdopen(os.dup(1), "w", buffering=1)
    sys.stdout = sys.stderr
    sys.path.insert(0, HERE)

    def send(x):
        channel.write(json.dumps(x) + "\n")

    try:
        spec = importlib.util.spec_from_file_location("student_agent", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        agent = module.QLearningAgent(n_actions=n_actions, train_episodes=episodes, seed=seed)
    except Exception:
        send({"error": traceback.format_exc()})
        return
    send("ready")

    pending_error = None
    for line in sys.stdin:
        msg = json.loads(line)
        cmd = msg[0]
        if cmd == "quit":
            break
        try:
            if pending_error:
                raise RuntimeError(pending_error)
            if cmd == "act":
                send(int(agent.act(msg[1])))
            elif cmd == "learn":
                agent.learn(*msg[1:])
            elif cmd == "end":
                agent.end_episode()
        except Exception:
            err = pending_error or traceback.format_exc()
            if cmd == "act":
                send({"error": err})
                return
            pending_error = err          # reported at the next act()


if __name__ == "__main__":
    main()
