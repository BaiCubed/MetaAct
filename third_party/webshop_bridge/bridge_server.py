import os
import json
import sys

sys.path.insert(0, os.environ.get("WEBSHOP_ROOT", "."))


def main() -> None:
    import os

    from web_agent_site.envs import WebAgentTextEnv

    import gym

    _np = os.environ.get("WEBSHOP_NUM_PRODUCTS", "100000")
    if _np == "full":
        env = gym.make("WebAgentTextEnv-v0", observation_mode="text",
                       num_products=None)
    else:
        env = gym.make(
            "WebAgentTextEnv-v0",
            observation_mode="text",
            num_products=int(_np),
            file_path=os.path.join(os.environ.get("WEBSHOP_ROOT", "."), "data", "items_shuffle_100k.json"),
        )
    print(json.dumps({"ready": True}), flush=True)

    goal = ""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "reset":
                obs, _ = env.reset(session=req.get("session"))
                goal = env.get_instruction_text() if hasattr(env, "get_instruction_text") else ""
                if not goal:
                    for ln in str(obs).splitlines():
                        if ln.strip().lower().startswith("instruction"):
                            goal = ln.split(":", 1)[-1].strip()
                            break
                print(json.dumps({"ok": True, "obs": str(obs), "goal": goal}), flush=True)
            elif cmd == "step":
                obs, reward, done, info = env.step(req.get("action", ""))
                print(json.dumps({
                    "ok": True, "obs": str(obs), "reward": float(reward or 0.0),
                    "done": bool(done), "score": float(reward or 0.0) * 100.0,
                }), flush=True)
            elif cmd == "actions":
                acts = env.get_available_actions()
                print(json.dumps({"ok": True, "actions": acts}), flush=True)
            elif cmd == "quit":
                break
            else:
                print(json.dumps({"ok": False, "error": f"unknown cmd {cmd}"}), flush=True)
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)


if __name__ == "__main__":
    main()
