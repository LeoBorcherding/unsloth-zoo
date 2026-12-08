"""Latest-main Flash-Next charts from runs/fnq-L-*.json (Colab G4 and A100 40GB, 2026-12-03)."""
import glob, json, os, sys
sys.path.insert(0, os.path.expanduser('~/.claude/skills/thick-charts'))
import thick_charts as tc


def step_mean(d):
    # Same as make_charts.step_mean: per-step times snap to the ~3 s status poll, so take the mean from step 3 on.
    st = {}
    for x in d.get('samples') or []:
        if len(x) > 5 and x[5] is not None and x[5] not in st: st[x[5]] = x[0]
    k = sorted(st)
    return round((st[k[-1]] - st[k[2]]) / (k[-1] - k[2]), 2) if len(k) >= 4 else None


H = os.path.dirname(os.path.abspath(__file__))
R = {os.path.basename(f)[4:-5]: json.load(open(f)) for f in glob.glob(os.path.join(H, 'runs/fnq-L-*.json'))}
GIB = 2**30
ok = lambda k: R[k]['status'] == 'completed'
vram = lambda k: (R[k].get('offload') or {}).get('vram_peak_bytes', 0) / GIB or R[k]['peak_gpu_mib'] / 1024
step = lambda k: step_mean(R[k]) or float(R[k]['median_step_s'])
REF = ('unslothai/unsloth main as of 2026-12-02 plus one measurement-only commit that allows 4-bit on this model (07dd3ead), '
       'unsloth-zoo main 7d5726f, transformers 5.24.1 in the latest-transformers sidecar. Qwen3.8-Flash-Next-FP8, LoRA r16, ctx 1024, batch 1, '
       'FineTome-100k, run through the Unsloth Studio training API, 2026-12-03. VRAM = Block Swap peak; step time = mean from step 3 on.')
lora = [k for k in ('L-c32', 'L-c36', 'L-c40', 'L-c44') if ok(k)]
q = [k for k in ('L-q-off', 'L-q-c16', 'L-q-c24', 'L-q-c40') if ok(k)]
lab = lambda k: 'Block Swap off' if R[k]['cfg'].get('offload', 0) == 0 else f"Count {R[k]['cfg']['offload']}"
kinds = lambda ks: ['base' if R[k]['cfg'].get('offload', 0) == 0 else min(i, 2) for i, k in enumerate(ks)]


def rows(ks, fn):
    return [(lab(k), round(fn(k), 1), kd) for k, kd in zip(ks, kinds(ks))]


tc.thick_chart(
    panels = [
        {'title': 'Peak VRAM', 'unit': 'GiB', 'groups': [('16-bit LoRA', rows(lora, vram)), ('QLoRA (4-bit)', rows(q, vram))]},
        {'title': 'Peak host RAM', 'unit': 'GiB of 177', 'groups': [('16-bit LoRA', rows(lora, lambda k: R[k]['peak_host_used_gib'])),
                                                                    ('QLoRA (4-bit)', rows(q, lambda k: R[k]['peak_host_used_gib']))]},
        {'title': 'Step time', 'unit': 's / step', 'groups': [('16-bit LoRA', rows(lora, step)), ('QLoRA (4-bit)', rows(q, step))]},
    ],
    title = 'Block Swap on current main: Flash-Next on one 96 GB card',
    subtitle = 'Each 4 more layers in host RAM frees 9 to 10 GiB of VRAM and costs under 1 s per step.',
    meta = ['Colab G4: RTX PRO 6000 Blackwell 96 GB, 177 GiB host RAM, Linux', 'Count = layers kept in host RAM (of 48)'],
    footnote = REF, out = os.path.join(H, 'charts/13-latest-main'), ncols = 3, width = 14.0)

d = 'L-disk-q-c48'
if ok(d):
    o = R[d]['offload']
    where = list(o['state'].values())
    tc.thick_chart(
        panels = [
            {'title': 'Where the 48 layers live', 'unit': 'layers', 'groups': [('A100 40GB, 83 GiB host RAM', [
                ('GPU', where.count('gpu'), 'base'), ('host RAM', where.count('host'), 0), ('local disk', where.count('disk'), 'new')])]},
            {'title': 'Cost', 'unit': '', 'groups': [('QLoRA, Count 48 + disk tier', [
                ('peak VRAM, GiB', round(vram(d), 1), 'base'), ('spilled to disk, GiB', round(o['disk_spill_written'] / GIB, 1), 'new'),
                ('s / step', round(step(d), 1), 'rival')])]},
        ],
        title = 'Disk tier: Flash-Next QLoRA on a 40 GB card with 83 GiB of RAM',
        subtitle = 'Layers that did not fit in host RAM spilled to local disk and it trained, about 10x slower per step than QLoRA on the 96 GB G4.',
        meta = ['Colab A100 40GB, Linux', 'UNSLOTH_OFFLOAD_HOST_LIMIT=40GB', '5 steps'],
        footnote = REF.replace('ctx 1024, batch 1', 'ctx 1024, batch 1, 5 steps') +
                   ' The 16-bit disk runs (Count 40/44/48) ran out of VM disk: the 186 GB model leaves ~57 GB free and the bf16 spill needs more. '
                   'QLoRA Count 40 with the disk tier hit CUDA OOM on the 40 GB card.',
        out = os.path.join(H, 'charts/14-disk-tier'), ncols = 2, width = 12.0)
