"""Flash-Next Block Swap sweep driven through Unsloth Studio's own training API, with UI screenshots.
Runs detached on the VM:  PLAN=a python3 fns_job.py   -> /content/fns/{runs,shots,logs}, progress.jsonl"""
import json, os, re, subprocess, sys, threading, time, urllib.request, urllib.error

ROOT = os.environ.get("FNQ_ROOT", "/content/fnq")
RUNS, SHOTS = f"{ROOT}/runs", f"{ROOT}/shots"
MODEL = os.environ.get("FNQ_MODEL", "unsloth/Qwen3.8-Flash-Next-FP8")
ZOO = os.environ.get("ZOO_REF", "git+https://github.com/unslothai/unsloth-zoo@7d5726f16b0437c9086cd934159cf2ce7d4989b7")
os.makedirs(RUNS, exist_ok = True); os.makedirs(SHOTS, exist_ok = True)
LOGIN = os.environ.get("FNQ_LOGIN", "/content/sbx/login")
BASE = os.environ.get("FNQ_BASE") or "http://127.0.0.1:%d" % json.load(open("/content/sbx/status.json")).get("port", 8888)


def log(ev):
    ev["t"] = time.time()
    open(f"{ROOT}/progress.jsonl", "a").write(json.dumps(ev) + "\n")
    print(json.dumps(ev), flush = True)


def call(method, path, body = None, timeout = 120):
    req = urllib.request.Request(BASE + path, method = method)
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + TOKEN[0])
    try:
        with urllib.request.urlopen(req, json.dumps(body).encode() if body is not None else None, timeout = timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:3000]
    except Exception as e:
        return 0, repr(e)[:500]


TOKEN = [""]


def login():
    u, p = open(LOGIN).read().split()[:2]
    req = urllib.request.Request(BASE + "/api/auth/login", method = "POST", data = json.dumps({"username": u, "password": p}).encode(),
                                 headers = {"Content-Type": "application/json"})
    TOKEN[0] = json.loads(urllib.request.urlopen(req, timeout = 60).read())["access_token"]


def studio_python():
    out = subprocess.run("ps -eo args", shell = True, capture_output = True, text = True).stdout
    for line in out.splitlines():
        if "run_server" in line or "serve.py" in line or "uvicorn" in line:
            exe = line.split()[0]
            if "python" in exe and os.path.exists(exe):
                return exe
    for c in (os.path.expanduser("~/.unsloth/studio/unsloth_studio/bin/python"), sys.executable):
        if os.path.exists(c):
            return c


def prep():
    py = studio_python()
    log({"event": "studio-python", "py": py})
    if not os.path.exists(f"{ROOT}/zoo_done"):
        r = subprocess.run([py, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", "unsloth-zoo @ " + ZOO], capture_output = True, text = True)
        log({"event": "zoo", "rc": r.returncode, "out": (r.stdout + r.stderr)[-800:]})
        # The training worker may run under a different interpreter than the server: cover python3 too.
        if py != "/usr/bin/python3":
            subprocess.run(["python3", "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", "unsloth-zoo @ " + ZOO], capture_output = True)
        open(f"{ROOT}/zoo_done", "w").write(ZOO)
    v = subprocess.run([py, "-c", "import unsloth_zoo,os;print(unsloth_zoo.__version__, os.path.dirname(unsloth_zoo.__file__))"], capture_output = True, text = True)
    log({"event": "zoo-version", "out": (v.stdout + v.stderr)[-300:]})
    t = time.time()
    subprocess.run([py, "-c", f"from huggingface_hub import snapshot_download as s; s({MODEL!r}, allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','tokenizer*','*.py'])"])
    log({"event": "downloaded", "s": round(time.time() - t)})
    # Studio's opt-in latest-transformers sidecar (Flash-Next needs transformers >= 5.20).
    backend = os.environ.get("FNQ_BACKEND", "/content/unsloth/studio/backend")
    code = ("import sys; sys.path.insert(0, %r)\nimport json, urllib.request\nimport utils.transformers_latest as tl\n"
            "_f = tl._fetch_remote_model_types\n"
            "tl._fetch_remote_model_types = lambda ref: _f(ref) or (_f(ref[:-2]) if ref.endswith('.0') else None)\n"
            "v = %r or json.load(urllib.request.urlopen('https://pypi.org/pypi/transformers/json', timeout=30))['info']['version']\n"
            "if %r:\n    tl._fetch_latest_pypi_version = lambda: v; tl.clear_caches()\n"
            "print(tl.install_latest_transformers(v))" % (backend, os.environ.get("TF_VERSION", "5.24.1"), os.environ.get("TF_VERSION", "5.24.1")))
    for i in range(5):
        r = subprocess.run([py, "-c", code], capture_output = True, text = True)
        log({"event": "latest-tf", "try": i, "out": (r.stdout + r.stderr)[-500:]})
        if "'success': True" in r.stdout:
            break
        time.sleep(30 * (i + 1))


def gpu_used_mib():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output = True, text = True).stdout.split()[0])
    except Exception:
        return None


def top_procs():
    import psutil
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            out.append((p.memory_info().rss, p.info["pid"], " ".join(p.info["cmdline"] or [])[:80]))
        except Exception:
            pass
    shm = next((int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("Shmem:")), 0)
    return {"shmem_gib": round(shm / 2**20, 1), "top": [[round(r / 2**30, 1), pid, c] for r, pid, c in sorted(out, reverse = True)[:4]]}


def host():
    import psutil
    vm = psutil.virtual_memory()
    rss = 0
    for p in psutil.process_iter(["cmdline"]):
        try:
            if "python" in " ".join(p.info["cmdline"] or [])[:200]:
                rss = max(rss, p.memory_info().rss)
        except Exception:
            pass
    return round((vm.total - vm.available) / 2**30, 1), round(rss / 2**30, 1), round(vm.total / 2**30, 1)


SHOT_JS = r'''
import asyncio, sys, json
from playwright.async_api import async_playwright
base, out, user, pw, path = sys.argv[1:6]
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.5)
        await pg.goto(base + "/login"); await pg.wait_for_timeout(3000)
        ins = await pg.query_selector_all("input")
        if len(ins) >= 2:
            await ins[0].fill(user); await ins[1].fill(pw); await pg.keyboard.press("Enter")
            await pg.wait_for_timeout(5000)
        await pg.goto(base + path); await pg.wait_for_timeout(9000)
        await pg.screenshot(path=out, full_page=True)
        await b.close()
asyncio.run(main())
'''


def shot(name, path = "/studio"):
    try:
        if not os.path.exists(f"{ROOT}/pw_done"):
            subprocess.run("python3 -m pip install -q playwright && python3 -m playwright install --with-deps chromium", shell = True, capture_output = True, timeout = 900)
            open(f"{ROOT}/pw_done", "w").write("1")
        open(f"{ROOT}/shot.py", "w").write(SHOT_JS)
        u, p = open("/content/sbx/login").read().split()[:2]
        r = subprocess.run(["python3", f"{ROOT}/shot.py", BASE, f"{SHOTS}/{name}.png", u, p, path], capture_output = True, text = True, timeout = 180)
        log({"event": "shot", "name": name, "ok": os.path.exists(f"{SHOTS}/{name}.png"), "err": r.stderr[-300:]})
    except Exception as e:
        log({"event": "shot", "name": name, "ok": False, "err": repr(e)[:300]})


def payload(c):
    body = {
        "model_name": MODEL, "training_type": c.get("ttype", "LoRA/QLoRA"), "load_in_4bit": c.get("load_in_4bit", False),
        "max_seq_length": c.get("ctx", 1024), "hf_dataset": "mlabonne/FineTome-100k", "format_type": "auto",
        "train_split": "train", "dataset_slice_start": 0, "dataset_slice_end": 400,
        "num_epochs": 1, "learning_rate": "2e-4", "batch_size": c.get("bs", 1), "gradient_accumulation_steps": c.get("accum", 1),
        "warmup_steps": 1, "max_steps": c.get("steps", 10), "save_steps": c.get("save_steps", 0), "packing": c.get("packing", True),
        "optim": c.get("optim", "paged_adamw_8bit"), "lr_scheduler_type": "linear", "use_lora": True,
        "lora_r": c.get("r", 16), "lora_alpha": c.get("r", 16), "lora_dropout": 0.0,
        "target_modules": c.get("targets", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        "gradient_checkpointing": "unsloth", "offload_layers": c.get("offload", 32), "prefetch_depth": c.get("prefetch", 2),
        "random_seed": 3407, "trust_remote_code": False, "train_on_completions": False,
        "finetune_attention_modules": c.get("attn", True), "finetune_mlp_modules": c.get("mlp", True),
    }
    if c.get("ttype") == "Continued Pretraining":
        body["embedding_learning_rate"] = "2e-5"
    if c.get("resume_of"):
        body["resume_from_checkpoint"] = json.load(open(f"{RUNS}/{c['resume_of']}.json"))["output_dir"]
    if c.get("budget") is not None:
        body["offload_vram_gb"] = c["budget"]
    return body


def run(c):
    out = f"{RUNS}/{c['id']}.json"
    if os.path.exists(out):
        return
    call("POST", "/api/train/stop", {}); call("POST", "/api/train/reset", {}); time.sleep(5)
    body = payload(c)
    log({"event": "start", "id": c["id"], "cfg": c})
    t0 = time.time()
    s, r = call("POST", "/api/train/start", body, timeout = 300)
    res = {"id": c["id"], "cfg": c, "start_http": s, "start_resp": r if isinstance(r, (dict, list)) else str(r)[:2000]}
    peak_gpu, peak_used, peak_rss, samples, last, phases, shots, offload = 0, 0, 0, [], None, {}, 0, None
    step_t = {}
    while s in (200, 201, 202) and time.time() - t0 < c.get("cutoff", 50 * 60):
        time.sleep(3)
        _, st = call("GET", "/api/train/status")
        if not isinstance(st, dict):
            continue
        ph = st.get("phase"); phases.setdefault(ph, round(time.time() - t0))
        g = gpu_used_mib(); used, rss, total = host()
        peak_gpu, peak_used, peak_rss = max(peak_gpu, g or 0), max(peak_used, used), max(peak_rss, rss)
        _, m = call("GET", "/api/train/metrics")
        step = m.get("current_step") if isinstance(m, dict) else None
        if step is not None and step not in step_t:
            step_t[step] = time.time() - t0
        _, o = call("GET", "/api/train/offload")
        if isinstance(o, dict) and o.get("active"):
            offload = o
        if len(samples) < 4000:
            samples.append([round(time.time() - t0, 1), ph, g, used, rss, step] + ([top_procs()] if len(samples) % 3 == 0 or used > 140 else []))
        if ph == "training" and step and step >= 3 and shots == 0:
            shots = 1
            threading.Thread(target = shot, args = (c["id"] + "-training",), daemon = True).start()
        if ph in ("completed", "error", "stopped") or (ph == "idle" and time.time() - t0 > 60):
            last = st
            break
        last = st
    if shots == 0 and c.get("shot_on_end", True):
        shot(c["id"] + "-end")
    steps = sorted(step_t.items())
    dts = [b[1] - a[1] for a, b in zip(steps, steps[1:])]
    dts_sorted = sorted(dts[1:]) if len(dts) > 2 else sorted(dts)
    res.update(status = (last or {}).get("phase"), error = (last or {}).get("error"), message = (last or {}).get("message"),
               warnings = (last or {}).get("warnings"), phases_at_s = phases, elapsed_s = round(time.time() - t0),
               peak_gpu_mib = peak_gpu, peak_host_used_gib = peak_used, peak_proc_rss_gib = peak_rss, host_total_gib = host()[2],
               median_step_s = round(dts_sorted[len(dts_sorted) // 2], 2) if dts_sorted else None, steps_seen = len(steps),
               offload = offload, samples = samples)
    _, m = call("GET", "/api/train/metrics")
    res["metrics"] = m if isinstance(m, dict) else str(m)[:500]
    res["disk_probe"] = subprocess.run("df -h /content /mnt/* 2>/dev/null; grep -ahiE 'disk tier|spill|UNSLOTH_OFFLOAD|compress|stripe|O_DIRECT|disk_layers' /content/sbx/serve.log | grep -v /api/ | tail -25",
                                       shell = True, capture_output = True, text = True).stdout[-5000:]
    res["log_hits"] = subprocess.run("grep -ahiE '4-bit|4bit|bnb|16-bit|trainable param|Tokenizing in process|Block Swap|offload|device_map|cpu|disk|meta|max_memory|dispatch' /content/sbx/serve.log | tail -40",
                                     shell = True, capture_output = True, text = True).stdout[-6000:]
    res["output_dir"] = (last or {}).get("output_dir") or newest_output()
    for act in c.get("post", []):
        try:
            res[act] = POST[act](c, res)
        except Exception as e:
            res[act] = {"crash": repr(e)[:800]}
        log({"event": "post", "id": c["id"], "act": act, "res": str(res[act])[:600]})
    json.dump(res, open(out, "w"), indent = 1)
    log({"event": "done", "id": c["id"], "status": res["status"], "peak_gpu_mib": peak_gpu, "rss": peak_rss,
         "median_step_s": res["median_step_s"], "error": (res["error"] or "")[:300]})
    call("POST", "/api/train/stop", {}); time.sleep(20)


OUT = os.path.expanduser("~/.unsloth/studio/outputs")


def newest_output():
    ds = [os.path.join(OUT, d) for d in os.listdir(OUT)] if os.path.isdir(OUT) else []
    return max(ds, key = os.path.getmtime) if ds else None


def wait_gpu_free(limit_mib = 3000, t = 600):
    end = time.time() + t
    while time.time() < end and (gpu_used_mib() or 0) > limit_mib:
        time.sleep(10)
    return gpu_used_mib()


def post_files(c, res):
    d = res["output_dir"]
    out = subprocess.run(f"du -sh {d} 2>&1; find {d} -maxdepth 2 | sort | head -40; cat {d}/adapter_config.json 2>/dev/null | head -c 1500",
                         shell = True, capture_output = True, text = True).stdout
    return {"listing": out[-4000:]}


def post_export(c, res):
    d = res["output_dir"]
    ck = d if os.path.exists(f"{d}/adapter_config.json") else None
    if ck is None:
        cks = sorted([x for x in os.listdir(d) if x.startswith("checkpoint-")], key = lambda x: int(x.split("-")[1]))
        ck = f"{d}/{cks[-1]}" if cks else d
    r = {"checkpoint": ck, "gpu_before": wait_gpu_free()}
    t = time.time(); peak = [0]
    stop = threading.Event()
    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], gpu_used_mib() or 0); time.sleep(3)
    threading.Thread(target = watch, daemon = True).start()
    r["load"] = call("POST", "/api/export/load-checkpoint", {"checkpoint_path": ck, "max_seq_length": 1024,
                     "load_in_4bit": c.get("load_in_4bit", False), "offload_layers": c.get("offload", 32)}, timeout = 3600)
    r["load_s"] = round(time.time() - t); t = time.time()
    r["export_lora_gguf"] = call("POST", "/api/export/export/lora", {"save_directory": f"{ROOT}/export-{c['id']}", "gguf": True,
                                 "gguf_outtype": "q8_0"}, timeout = 3600)
    r["export_s"] = round(time.time() - t)
    stop.set(); r["peak_gpu_mib"] = peak[0]
    r["files"] = subprocess.run(f"du -sh {ROOT}/export-{c['id']}; find {ROOT}/export-{c['id']} -type f -exec ls -la {{}} +", shell = True,
                                capture_output = True, text = True).stdout[-3000:]
    _, lg = call("GET", "/api/export/logs")
    r["logs"] = str(lg)[-4000:]
    r["cleanup"] = call("POST", "/api/export/cleanup", {})
    return r


GEN = r'''
import json, sys, time, torch
from unsloth import FastLanguageModel
d, off, q4 = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
t = time.time()
model, tok = FastLanguageModel.from_pretrained(d, max_seq_length = 1024, load_in_4bit = q4, offload_layers = off)
r = {"load_s": round(time.time() - t), "peft": type(model).__name__}
FastLanguageModel.for_inference(model)
msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt = True, return_tensors = "pt", enable_thinking = False).to("cuda")
def gen():
    t = time.time()
    o = model.generate(input_ids = ids, max_new_tokens = 64, do_sample = False)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens = True), round(time.time() - t, 1)
r["with_adapter"], r["gen_s"] = gen()
with model.disable_adapter():
    r["base"], _ = gen()
txt = open("/content/fnq/eval.txt").read()
e = tok(txt, return_tensors = "pt", truncation = True, max_length = 512).to("cuda")
with torch.no_grad():
    r["loss_adapter"] = float(model(**e, labels = e["input_ids"]).loss)
    with model.disable_adapter():
        r["loss_base"] = float(model(**e, labels = e["input_ids"]).loss)
r["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
print("GENRESULT " + json.dumps(r))
'''


def post_gen(c, res):
    d = res["output_dir"]
    if not os.path.exists(f"{d}/adapter_config.json"):
        cks = sorted([x for x in os.listdir(d) if x.startswith("checkpoint-")], key = lambda x: int(x.split("-")[1]))
        d = f"{d}/{cks[-1]}"
    call("POST", "/api/export/cleanup", {})
    gb = wait_gpu_free()
    open(f"{ROOT}/gen.py", "w").write(GEN)
    # Eval text: a FineTome row the run trained on, so the adapter's loss should be lower than the base's.
    py = studio_python()
    subprocess.run([py, "-c", "import datasets,json;r=datasets.load_dataset('mlabonne/FineTome-100k',split='train[:3]');"
                    "open('/content/fnq/eval.txt','w').write('\\n'.join(t['value'] for t in r[1]['conversations']))"], capture_output = True)
    p = subprocess.run([py, f"{ROOT}/gen.py", d, str(c.get("offload", 32)), "1" if c.get("load_in_4bit") else "0"],
                       capture_output = True, text = True, timeout = 3600, cwd = ROOT)
    line = next((l for l in p.stdout.splitlines() if l.startswith("GENRESULT ")), None)
    return {"gpu_before": gb, "rc": p.returncode, "adapter_dir": d,
            "result": json.loads(line[10:]) if line else None, "tail": (p.stdout + p.stderr)[-3000:]}


POST = {"files": post_files, "export": post_export, "gen": post_gen}

P = {"steps": 10}
Q = dict(load_in_4bit = True)
PLANS = {
    "a": [dict(id = "q-off", offload = 0, **Q), dict(id = "q-c8", offload = 8, **Q),
          dict(id = "q-c16", offload = 16, **Q), dict(id = "q-c24", offload = 24, **Q)],
    "b": [dict(id = "q-c16-ctx4096", offload = 16, ctx = 4096, **Q), dict(id = "q-c16-bs2", offload = 16, bs = 2, **Q),
          dict(id = "q-c16-r64", offload = 16, r = 64, **Q),
          dict(id = "cpt-c36", offload = 36, ttype = "Continued Pretraining"),
          dict(id = "cpt-q-c16", offload = 16, ttype = "Continued Pretraining", **Q)],
    "d": [dict(id = "cpt-emb-q-c24", offload = 24, ttype = "Continued Pretraining", **Q,
               targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"])],
    "e": [dict(id = "e-save-c32", offload = 32, save_steps = 5, post = ["files", "gen", "export"]),
          dict(id = "e-resume-c32", offload = 32, steps = 20, save_steps = 5, resume_of = "e-save-c32", post = ["files"]),
          dict(id = "f-long-c32", offload = 32, steps = 200, cutoff = 75 * 60),
          dict(id = "e-pf1-c36", offload = 36, prefetch = 1), dict(id = "e-pf3-c36", offload = 36, prefetch = 3),
          dict(id = "e-ga4-c32", offload = 32, accum = 4)],
    "f": [dict(id = "f-long-q-c16", offload = 16, steps = 200, cutoff = 75 * 60, **Q),
          dict(id = "f-q-off-rerun", offload = 0, **Q),
          dict(id = "f-q-c16-ctx8192", offload = 16, ctx = 8192, **Q), dict(id = "f-q-c24-ctx8192", offload = 24, ctx = 8192, **Q),
          dict(id = "f-q-c16-ga4", offload = 16, accum = 4, **Q), dict(id = "f-c36-ctx8192", offload = 36, ctx = 8192)],
    "s211": [dict(id = "s211-c32", offload = 32), dict(id = "s211-c36", offload = 36)],
    "tf522": [dict(id = "tf522-c32", offload = 32), dict(id = "tf522-q-c16", offload = 16, **Q)],
    "t2": [dict(id = "t2-save-c32", offload = 32, save_steps = 5, post = ["files", "gen", "export"]),
           dict(id = "t2-resume-c32", offload = 32, steps = 20, save_steps = 5, resume_of = "t2-save-c32", post = ["files"]),
           dict(id = "t2-long-c32", offload = 32, steps = 200, cutoff = 75 * 60),
           dict(id = "t2-pf1-c36", offload = 36, prefetch = 1), dict(id = "t2-pf3-c36", offload = 36, prefetch = 3),
           dict(id = "t2-ga4-c32", offload = 32, accum = 4), dict(id = "t2-c36-ctx8192", offload = 36, ctx = 8192)],
    "z989": [dict(id = "z989-c32", offload = 32), dict(id = "z989-save-c32", offload = 32, save_steps = 5, post = ["files", "gen", "export"])],
    "r44": [dict(id = "r44-c32", offload = 32)],
    "La": [dict(id = "L-c32", offload = 32), dict(id = "L-c36", offload = 36), dict(id = "L-c40", offload = 40),
           dict(id = "L-c44", offload = 44), dict(id = "L-c36-bs2", offload = 36, bs = 2),
           dict(id = "L-c36-ctx4096", offload = 36, ctx = 4096), dict(id = "L-long-c40", offload = 40, steps = 100, cutoff = 75 * 60)],
    "Lb": [dict(id = "L-q-off", offload = 0, **Q), dict(id = "L-q-c16", offload = 16, **Q), dict(id = "L-q-c24", offload = 24, **Q),
           dict(id = "L-q-c40", offload = 40, **Q), dict(id = "L-q-c16-bs2", offload = 16, bs = 2, **Q),
           dict(id = "L-q-c16-ctx4096", offload = 16, ctx = 4096, **Q),
           dict(id = "L-save-q-c16", offload = 16, save_steps = 5, post = ["files", "gen", "export"], **Q)],
    "Ld": [dict(id = "L-disk-c40", offload = 40, steps = 5, cutoff = 90 * 60), dict(id = "L-disk-q-c40", offload = 40, steps = 5, cutoff = 90 * 60, **Q),
           dict(id = "L-disk-c44", offload = 44, steps = 5, cutoff = 90 * 60), dict(id = "L-disk-q-c48", offload = 48, steps = 5, cutoff = 90 * 60, **Q),
           dict(id = "L-disk-c48", offload = 48, steps = 5, cutoff = 120 * 60)],
    "smain": [dict(id = "smain-c36", offload = 36)],
    "g": [dict(id = "g-c36", offload = 36), dict(id = "g-q-c40", offload = 40, **Q), dict(id = "g-q-c32", offload = 32, **Q)],
    "c": [dict(id = "q-c32", offload = 32, **Q), dict(id = "q-c40", offload = 40, **Q),
          dict(id = "q-c24-bs2", offload = 24, bs = 2, **Q), dict(id = "q-c24-ctx4096", offload = 24, ctx = 4096, **Q),
          dict(id = "cpt-q-c24", offload = 24, ttype = "Continued Pretraining", **Q)],
}

if __name__ == "__main__":
    login()
    log({"event": "plan-start", "plan": os.environ["PLAN"]})
    prep(); login()
    shot("00-studio-home", "/")
    for c in [c for p in os.environ["PLAN"].split(",") for c in PLANS[p]]:
        c = {**P, **c}
        try:
            login(); run(c)
        except Exception as e:
            log({"event": "case-crash", "id": c["id"], "err": repr(e)[:500]})
    log({"event": "plan-done"})
