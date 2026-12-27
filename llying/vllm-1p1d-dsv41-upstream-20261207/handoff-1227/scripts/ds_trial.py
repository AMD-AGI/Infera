"""ds_trial.py CONTAINER CONF OUT MAX_MIN (12-25): starts CONTAINER's server again under the name lyl-dsv41-ds-trial with CONF's
docker args and PRE, after removing CONTAINER, waits until it serves or dies, sends one completion, removes it. For a
start-up check on the two GPUs a dead dsweep server left idle in phase 0 (not scored)."""
import json, os, subprocess, sys, time, urllib.request
src, conf, out, max_min = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
run = lambda *a, **k: subprocess.run(a, capture_output=True, text=True, **k)
c = json.loads(run("docker", "inspect", src).stdout)[0]
hc, cfg = c["HostConfig"], c["Config"]
sh = run("bash", "-c", 'source "$1"; printf "%s\\0" "$PRE" "${DOCK[@]}"', "_", conf).stdout.split("\0")[:-1]
pre, dock = sh[0], sh[1:]
os.makedirs(out + "/steplog", exist_ok=True); run("chmod", "-R", "777", out)
binds = [b if ":/lyl-out" not in b else f"{out}:/lyl-out" for b in hc["Binds"]]
extra = {dock[i + 1].split(":")[1] for i, a in enumerate(dock) if a == "-v"}
binds = [b for b in binds if b.split(":")[1] not in extra]
base = json.loads(run("docker", "image", "inspect", cfg["Image"]).stdout)[0]["Config"]["Env"]
cmd = list(cfg["Cmd"]); assert cmd[2] == "_", cmd[:5]; cmd[4] = pre
port = cmd[cmd.index("--port") + 1]; model = cmd[cmd.index("--served-model-name") + 1]
args = ["docker", "run", "-d", "--name", "lyl-dsv41-ds-trial", "--network=host", f"--shm-size={hc['ShmSize']}", "--device=/dev/kfd", "--device=/dev/dri",
        "--cap-add=SYS_PTRACE", "--cap-add=IPC_LOCK", "--security-opt", "seccomp=unconfined", "--ulimit", "memlock=-1:-1", "--ulimit", "nofile=1048576:1048576"]
for g in hc.get("GroupAdd") or []: args += ["--group-add", g]
for b in binds: args += ["-v", b]
for e in cfg["Env"]:
    if e not in base: args += ["-e", e]
args += dock + ["--entrypoint", cfg["Entrypoint"][0], cfg["Image"], *cmd]
open(out + "/cmd.json", "w").write(json.dumps(args, indent=1))
run("docker", "rm", "-f", src, "lyl-dsv41-ds-trial"); time.sleep(15)
r = run(*args); print("run rc", r.returncode, r.stderr[-300:], flush=True)
if r.returncode: sys.exit(1)
log = subprocess.Popen(f"docker logs -f lyl-dsv41-ds-trial > {out}/server.log 2>&1", shell=True)
t0, state = time.time(), "timeout"
while time.time() - t0 < max_min * 60:
    if not run("docker", "ps", "-q", "-f", "name=^lyl-dsv41-ds-trial$").stdout.strip(): state = "died"; break
    if "HSA_STATUS_ERROR" in open(out + "/server.log", errors="replace").read(): state = "gpu fault"; break
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5); state = "ready"; break
    except Exception: time.sleep(5)
print(f"TRIAL {state} after {time.time() - t0:.0f} s", flush=True)
if state == "ready":
    try:
        q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps({"model": model, "prompt": "one two three four five six seven eight", "max_tokens": 64, "ignore_eos": True}).encode(), {"Content-Type": "application/json"})
        print("TRIAL completion", json.loads(urllib.request.urlopen(q, timeout=120).read())["usage"], flush=True)
    except Exception as e: print("TRIAL completion failed", e, flush=True)
    time.sleep(3); print("TRIAL faults after the request:", open(out + "/server.log", errors="replace").read().count("HSA_STATUS_ERROR"), flush=True)
run("docker", "rm", "-f", "lyl-dsv41-ds-trial")
