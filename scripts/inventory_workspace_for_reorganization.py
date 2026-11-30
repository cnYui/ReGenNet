"""只读盘点 ReGenNet 的 save/ 与 results/，输出逐项 CSV 与汇总 JSON。不移动、不修改任何文件。"""
import csv
import datetime
import json
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict

ROOT = "/home/rpartx3080/CodeSpace/ReGenNet"
OUT_CSV = sys.argv[1]
OUT_JSON = sys.argv[2]
CK_KEYS = ("checkpoint", "best_checkpoint", "model_path", "run_dir", "save_dir", "checkpoint_path", "ckpt")
CONTAINERS = ("xyz_loss_optimal", "xyz_loss_optimal_formal")


def rel(p):
    return os.path.relpath(p, ROOT)


def walk_files(p):
    if os.path.isfile(p):
        return [p]
    return [os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs]


def size_of(p):
    return sum(os.path.getsize(f) for f in walk_files(p) if not os.path.islink(f))


def min_mtime(p):
    ts = [os.path.getmtime(f) for f in walk_files(p) if not os.path.islink(f)]
    if not ts:
        ts = [os.path.getmtime(p)]
    return datetime.datetime.fromtimestamp(min(ts)).strftime("%Y%m%d")


def run_key_of(path):
    """把 json 里记录的 checkpoint/save_dir 路径归一到 save 下的 run 目录（相对仓库）。"""
    if "NTU2PForecast" in path:
        return None
    i = path.find("save/")
    if i < 0:
        return None
    parts = path[i:].rstrip("/").split("/")
    if len(parts) < 2:
        return None
    if parts[1] == "forecasting":
        if len(parts) < 4:
            return None
        if parts[3] in CONTAINERS and len(parts) >= 5:
            return "/".join(parts[:5])
        return "/".join(parts[:4])
    if parts[1] in ("chi3d", "ntu", "cmdm", "humanml_trans_enc_512"):
        return "/".join(parts[:2])
    return "/".join(parts[:3])


_ref_cache = {}


def json_refs(p):
    if p in _ref_cache:
        return _ref_cache[p]
    out = Counter()
    if p.endswith(".json") and os.path.getsize(p) < 40e6:
        try:
            d = json.load(open(p))
        except Exception:
            d = None

        def walk(o, depth):
            if depth > 5:
                return
            if isinstance(o, dict):
                for k, v in o.items():
                    if isinstance(v, str) and (k in CK_KEYS) and "save/" in v:
                        r = run_key_of(v)
                        if r:
                            out[r] += 1
                    else:
                        walk(v, depth + 1)
            elif isinstance(o, list):
                for v in o[:5000]:
                    walk(v, depth + 1)

        walk(d, 0)
    _ref_cache[p] = out
    return out


def refs_of(p):
    c = Counter()
    for f in walk_files(p):
        c.update(json_refs(f))
    return c


# ---------------------------------------------------------------- save/ 中的训练 run

def kfmt(steps):
    steps = int(steps)
    return "{}k".format(steps // 1000) if steps % 1000 == 0 and steps >= 1000 else "{}step".format(steps)


def h(s):
    return s.replace("_", "-")


def parse_ntu(name, args):
    """返回 (track, group, exp_config, split, seed, steps, confidence, note)。"""
    seed = args.get("seed")
    steps = args.get("num_steps")
    man = str(args.get("manifest_path") or "")
    split = "subjval" if "subjval" in man else ("original" if "phase0_gates" in man else None)
    m = re.fullmatch(r"ntu2p_v2(?:(subj)|fold(\d)_subjval)?_(.+)_s(\d)_(\d+)", name)
    if m:
        subj, fold, cfg, s, st = m.groups()
        short = {"A6-F-A5f0.05-A4-GH0.5-FD2": "FD2", "A6-F-A5f0.05-A4-GH0.5-FD5": "FD5"}.get(cfg, cfg)
        if fold is not None:
            return ("NTU2P", "ntu2p-trackb-crossfit-base", "v2-" + short, "subjval-fold" + fold, s, st, "high",
                    "Track B 交叉拟合底座（manifest_fold{}），OOF 残差库来源".format(fold))
        grp = "ntu2p-v2subj-screen" if subj else ("ntu2p-v2-fd2" if short == "FD2" else "ntu2p-v2-screen")
        note = "主线 v2+FD2" if short == "FD2" else ""
        return ("NTU2P", grp, "v2-" + short, "subjval" if subj else "original", s, st, "high", note)
    m = re.fullmatch(r"ntu2p_jitflow_subjval_(J[^_]+)_s(\d)_(\d+)(_grpo1500)?(_invalid_unscaled_pg)?", name)
    if m:
        cfg, s, st, grpo, inv = m.groups()
        c = "jitflow-" + cfg + ("-grpo1500" if grpo else "") + ("-invalid-unscaled-pg" if inv else "")
        note = "GRPO 微调（底座 J4-tmix 5000）" if grpo else ""
        if inv:
            note += "；按文档作废的未缩放 PG 版本"
        return ("NTU2P", "ntu2p-jitflow", c, "subjval", s, st, "high", note.strip("；"))
    m = re.fullmatch(r"ntu2p_graphdiff_subjval_([CF]\d)_s(\d)_(\d+)", name)
    if m:
        return ("NTU2P", "ntu2p-graphdiff", "graphdiff-" + m.group(1), "subjval", m.group(2), m.group(3), "high", "")
    if name == "ntu2p_graphdiff_smoke_20261014":
        return ("NTU2P", "ntu2p-graphdiff", "graphdiff-smoke", "subjval", seed, steps, "high", "名字带日期后缀")
    m = re.fullmatch(r"ntu2p_trackb_subjval_(main|insample)_s(\d)_(\d+)", name)
    if m:
        return ("NTU2P", "ntu2p-trackb-resdiff", "trackb-resdiff-" + m.group(1), "subjval", m.group(2), m.group(3), "high",
                "残差扩散（ResDiff-OOF+），不采纳")
    m = re.fullmatch(r"ntu2p_residual_refiner_xyz_artic_(cosema|ema|final|inter10|inter1|inter3|rootdct)_s2_5_dct1_root01_s(\d)_(\d+)", name)
    if m:
        v, s, st = m.groups()
        grp = {"final": "ntu2p-final-10k", "ema": "ntu2p-lr-ema", "cosema": "ntu2p-lr-ema"}.get(v, "ntu2p-root-inter")
        return ("NTU2P", grp, "refiner-artic-" + v, "original", s, st, "high", "配置 s2_5_dct1_root01（摆动恢复 Stage 2 第 5 组）")
    m = re.fullmatch(r"ntu2p_residual_refiner_xyz_artic_s([123])_(.+?)_s(\d)_(\d+)(_interrupted_\d+)?", name)
    if m:
        stg, cfg, s, st, intr = m.groups()
        c = "refiner-artic-s{}-{}".format(stg, cfg) + ("-interrupted" if intr else "")
        if stg == "3":
            c = "refiner-artic-s3-" + cfg + ("-interrupted" if intr else "")
        return ("NTU2P", "ntu2p-articulation-stage" + stg, c, "original", s, st, "high",
                "中断的重复训练" if intr else "")
    m = re.fullmatch(r"ntu2p_residual_refiner_xyz_artic_stage(\d)_smoke_s(\d)_(\d+)", name)
    if m:
        return ("NTU2P", "ntu2p-articulation-stage" + m.group(1), "refiner-artic-stage{}-smoke".format(m.group(1)),
                "original", m.group(2), m.group(3), "high", "smoke")
    m = re.fullmatch(r"ntu2p_residual_refiner_xyz_(smoke|retrain|inter001|inter005|inter01)_s(\d)_(\d+)", name)
    if m:
        v = m.group(1)
        grp = "ntu2p-residual-inter-ablation" if v.startswith("inter") else "ntu2p-residual-refiner"
        cfg = {"inter001": "refiner-inter0.01", "inter005": "refiner-inter0.05", "inter01": "refiner-inter0.1",
               "retrain": "refiner-retrain", "smoke": "refiner-smoke"}[v]
        return ("NTU2P", grp, cfg, "original", m.group(2), m.group(3), "high", "")
    m = re.fullmatch(r"ntu2p_independent_single_person_o10_p50_(cuda_full|cuda_retrain|subjval)_s(\d)_(\d+)", name)
    if m:
        v = m.group(1)
        cfg = {"cuda_full": "single-person-baseline-first", "cuda_retrain": "single-person-baseline",
               "subjval": "single-person-baseline"}[v]
        note = {"cuda_full": "首次训练；后续评价用 cuda_retrain",
                "cuda_retrain": "原协议 v2/refiner 的 --baseline_checkpoint（权重已删，NTU2PForecast 有副本）",
                "subjval": "H-val 协议的 --baseline_checkpoint（权重已删，NTU2PForecast 有副本）"}[v]
        return ("NTU2P", "ntu2p-single-person-baseline", cfg, "subjval" if v == "subjval" else "original",
                m.group(2), m.group(3), "high", note)
    m = re.fullmatch(r"ntu2p_diffusion_o10_p50_(.+?)(?:_s(\d))?(?:_(\d+))?", name)
    if m:
        cfg = {"direct_xyz_formal": "diffusion-direct-xyz-ref", "ldm_inter_cuda_full": "diffusion-ldm-inter",
               "ldm_inter_exploratory": "diffusion-ldm-inter-exploratory", "ldm_inter_fidretrain": "diffusion-ldm-inter-fidretrain",
               "ldm_only": "diffusion-ldm-only", "train_inter_smoke": "diffusion-train-inter-smoke"}.get(m.group(1), "diffusion-" + h(m.group(1)))
        note = "2026-11-26 为 NTU2PForecast FID 方法 1 重训" if "fidretrain" in name else ""
        return ("NTU2P", "ntu2p-regennet-diffusion", cfg, "original", m.group(2) or seed, m.group(3) or steps, "high", note)
    m = re.fullmatch(r"ntu2p_cross_person_(attention_o10_p50_cuda_full|probe_1step|smoke_2step)(?:_s(\d)_(\d+))?", name)
    if m:
        cfg = {"attention_o10_p50_cuda_full": "crossattn-diffusion", "probe_1step": "crossattn-probe-1step",
               "smoke_2step": "crossattn-smoke-2step"}[m.group(1)]
        return ("NTU2P", "ntu2p-cross-person-attn", cfg, "original", m.group(2) or seed, m.group(3) or steps, "high", "")
    # NTU 旧协议 w60 o20 p40（xyz 回归）
    if name.startswith("xyz_action_classifier"):
        return ("识别网络", "ntu-xyz-action-classifier", "xyz-action-cls-" + h(name.replace("xyz_action_classifier_", "").replace("_s0", "")),
                "ntu120-o20p40", seed, steps, "high", "xyz 动作识别网络（旧协议门槛）")
    if name in ("action_classifier_smoke", "action_classifier_generated_path_smoke") or name.startswith("phase6_action_classifier"):
        cfg = "rot6d-action-cls-" + h(name.replace("action_classifier_", "").replace("phase6_", "").replace("_s0", ""))
        cfg = cfg.replace("-action-cls-action-cls", "-action-cls")
        return ("识别网络", "cmdm-action-classifier", cfg, "ntu120-o20p40", seed, steps, "high", "CMDM 生成动作一致性分类器")
    m = re.fullmatch(r"xyz_transformer_len60_o20_p40_(h256_l3)_s(\d)_(\d+)", name)
    if m:
        return ("NTU旧协议", "ntu-xyz-transformer", "xyz-transformer-" + h(m.group(1)), "ntu120-o20p40", m.group(2), m.group(3), "high", "")
    if name.startswith("xyz_redesign_smoke"):
        return ("NTU旧协议", "ntu-xyz-redesign", "xyz-redesign-" + h(name.replace("xyz_redesign_", "")), "ntu120-o20p40", seed, steps, "high", "smoke")
    m = re.fullmatch(r"xyz_loss_(.+?)(?:_s(\d))?", name)
    if m:
        return ("NTU旧协议", "ntu-xyz-loss", "xyz-loss-" + h(m.group(1)), "ntu120-o20p40", m.group(2) or seed, steps, "high", "")
    # CMDM（ForecastingCMDMDecoder，w60 o20 p40）
    m = re.fullmatch(r"(p2|phase6)_cmdm_decoder_len60_o20_p40_(smoke|h256_l4_s(\d)_(\d+))", name)
    if m:
        cfg = "cmdm-decoder-smoke" if m.group(2) == "smoke" else "cmdm-decoder-h256-l4"
        grp = "cmdm-p2-smoke" if m.group(1) == "p2" else "cmdm-phase6"
        return ("CMDM", grp, cfg, "ntu120-o20p40", m.group(3) or seed, m.group(4) or steps, "high", "")
    m = re.fullmatch(r"phase6d_(.+?)(?:_h256_l4_s(\d)_(\d+))?", name)
    if m:
        return ("CMDM", "cmdm-phase6d-highnoise-ft", "cmdm-" + h(m.group(1)), "ntu120-o20p40", m.group(2) or seed,
                m.group(3) or steps, "high", "高噪声/一步微调（名字里的步数是结束步）")
    return ("其它", "unknown", h(name), split or "?", seed, steps, "low", "未匹配命名规则")


def parse_ih(name, args):
    seed = args.get("seed")
    steps = args.get("num_steps")
    m = re.fullmatch(r"p(\d)_(.+?)(?:_s(\d)_(\d+))?", name)
    if not m:
        return ("InterHuman", "ih-misc", h(name), "interhuman", seed, steps, "medium", "")
    ph, body, s, st = m.groups()
    body = body.replace("main_", "")
    if ph in ("3", "4") and body in ("concat_h256_l2", "independent_h256_l2", "relation_h256_r128_l2"):
        grp = "ih-main"
    elif ph == "5" and not body.startswith("ablation"):
        grp = "ih-main"
    elif body.startswith("ablation"):
        grp = "ih-p5-ablation"
        body = body.replace("ablation_", "")
    else:
        grp = "ih-p{}".format(ph)
    prefix = {"ih-main": "ih-main", "ih-p5-ablation": "ih-ablation"}.get(grp, "ih-p" + ph)
    return ("InterHuman", grp, prefix + "-" + h(body), "interhuman", s if s is not None else seed,
            st if st is not None else steps, "high", "协议 150/30/120")


def enumerate_save():
    rows = []
    run_dirs = []
    for top in ("chi3d", "ntu"):
        run_dirs.append(("upstream", os.path.join(ROOT, "save", top)))
    for d in sorted(os.listdir(os.path.join(ROOT, "save/interhuman"))):
        run_dirs.append(("ih_gen", os.path.join(ROOT, "save/interhuman", d)))
    for d in sorted(os.listdir(os.path.join(ROOT, "save/forecasting/interhuman"))):
        run_dirs.append(("ih", os.path.join(ROOT, "save/forecasting/interhuman", d)))
    for d in sorted(os.listdir(os.path.join(ROOT, "save/forecasting/ntu120_label"))):
        p = os.path.join(ROOT, "save/forecasting/ntu120_label", d)
        if d in CONTAINERS:
            for c in sorted(os.listdir(p)):
                run_dirs.append(("search:" + d, os.path.join(p, c)))
            loose = [f for f in os.listdir(p) if os.path.isfile(os.path.join(p, f))]
            if loose:
                print("容器有散落文件", d, loose)
        else:
            run_dirs.append(("ntu", p))
    for src, p in run_dirs:
        name = os.path.basename(p)
        args_path = os.path.join(p, "args.json")
        args = {}
        if os.path.exists(args_path):
            try:
                args = json.load(open(args_path))
            except Exception:
                args = {}
        files = walk_files(p)
        base = [os.path.basename(f) for f in files]
        n_model = sum(1 for b in base if re.fullmatch(r"model\d+\.pt", b))
        n_ema_model = sum(1 for f in files if re.fullmatch(r"model\d+\.pt", os.path.basename(f)) and "/ema/" in f)
        n_opt = sum(1 for b in base if re.fullmatch(r"opt\d+\.pt", b))
        n_arrays = sum(1 for b in base if b.endswith(".pt") and "arrays" in b)
        n_other_pt = sum(1 for b in base if b.endswith(".pt")) - n_model - n_opt - n_arrays
        opt_bytes = sum(os.path.getsize(f) for f in files if re.fullmatch(r"opt\d+\.pt", os.path.basename(f)))
        sz = sum(os.path.getsize(f) for f in files)
        ca = args.get("created_at")
        if ca:
            created = str(ca)[:10].replace("-", "")
            created_src = "args.created_at"
        else:
            created = min_mtime(p)
            created_src = "min_mtime"
        has_ck = "yes" if n_model else ("opt_only" if n_opt else "no")
        is_run = bool(args) or "train_log.jsonl" in base
        refs = refs_of(p) if not is_run else Counter()
        if src == "upstream":
            track, grp = "其它", "upstream-pretrained"
            cfg = "upstream-" + h(os.path.basename(os.path.dirname(args.get("save_dir", "x/x")))) + "-" + h(os.path.basename(args.get("save_dir", "x")))
            split, seed, steps, conf = args.get("dataset"), args.get("seed"), args.get("num_steps"), "low"
            note = "上游 ReGenNet 官方预训练模型的 args.json（save_dir={}，权重已于 08-22 清理）；非本项目训练".format(args.get("save_dir"))
        elif src == "ih_gen":
            track, grp = "InterHuman", "ih-regennet-gen"
            cfg = "regennet-gen-" + h(name)
            split, seed, steps, conf = "interhuman", args.get("seed"), args.get("num_steps"), "high"
            note = "ReGenNet 原生成模型在 InterHuman 上的复现/烟测（非 forecasting）"
            if "50000_baseline" in name:
                note += "；50K baseline 按用户要求在 20000 步停止"
        elif src == "ih":
            track, grp, cfg, split, seed, steps, conf, note = parse_ih(name, args)
        elif src.startswith("search:"):
            cont = src.split(":")[1]
            m = re.fullmatch(r"(.+)_s(\d)", name)
            trial, seed = (m.group(1), m.group(2)) if m else (name, args.get("seed"))
            track = "NTU旧协议"
            grp = "ntu-xyz-loss-search" if cont == "xyz_loss_optimal" else "ntu-xyz-loss-search-formal"
            cfg = "xyz-loss-search-" + h(trial) if cont == "xyz_loss_optimal" else "xyz-loss-formal-" + h(trial)
            split, steps, conf = "ntu120-o20p40-opt", args.get("num_steps"), "high"
            note = "{} 搜索的一个 trial".format(cont)
            if trial.startswith("stageC_classifier"):
                track, grp = "识别网络", "ntu-xyz-action-classifier"
                cfg = "xyz-action-cls-search-" + h(trial)
                note = "xyz_loss_optimal 搜索 Stage C 的 xyz 动作识别网络（temporal_cnn_xyz_action_classifier）"
        else:
            track, grp, cfg, split, seed, steps, conf, note = parse_ntu(name, args)
        if not is_run:
            kind = "eval" if len(refs) == 1 else "other"
        else:
            kind = "run"
        extra = []
        if n_opt and not n_model:
            extra.append("仅剩 opt*.pt {} 个（{:.2f} GB，无 model 权重，无法恢复模型）".format(n_opt, opt_bytes / 1e9))
        if n_model:
            extra.append("model*.pt {} 个（其中 ema/ {} 个）".format(n_model, n_ema_model))
        if n_arrays:
            extra.append("save 目录内含评价数组 {} 个".format(n_arrays))
        if any(b.startswith("eval_") and b.endswith(".json") for b in base) or "metrics_val.json" in base:
            extra.append("save 目录内含评价 json")
        if not args and is_run:
            extra.append("无 args.json")
        rows.append(OrderedDict(
            old_path=rel(p) + "/", kind=kind, size_bytes=sz, created_date=created, project_track=track, experiment_group=grp,
            config=cfg, split_or_dataset=split, seed="" if seed is None else str(seed), has_checkpoint=has_ck,
            suggested_new_path="", confidence=conf, note="；".join([x for x in [note] + extra if x]),
            _steps=steps, _created_src=created_src, _src=src, _name=name, _refs=dict(refs), _nopt=n_opt, _opt_bytes=opt_bytes,
            _nmodel=n_model, _nfiles=len(files), _args=bool(args)))
    return rows


def assign_run_names(rows):
    runs = [r for r in rows if r["kind"] == "run"]
    for r in runs:
        # 名字用 _ 分隔字段，配置与划分内部只能用 -
        r["config"] = h(str(r["config"]))
        r["split_or_dataset"] = h(str(r["split_or_dataset"]))
    key = defaultdict(list)
    for r in runs:
        key[(r["config"], r["split_or_dataset"], r["seed"])].append(r)
    for k, members in key.items():
        if len(members) > 1:
            mx = max(int(m["_steps"] or 0) for m in members)
            for m in members:
                st = int(m["_steps"] or 0)
                if st != mx or sum(1 for x in members if int(x["_steps"] or 0) == mx) > 1:
                    m["config"] = m["config"] + "-" + kfmt(st) if st else m["config"]
                    m["note"] = (m["note"] + "；" if m["note"] else "") + "同名冲突，名字加步数"
    seen = Counter()
    for r in runs:
        seed = r["seed"] if r["seed"] != "" else "x"
        nm = "{}_{}_{}_s{}".format(r["created_date"], r["config"], r["split_or_dataset"], seed)
        seen[nm] += 1
        r["_new_run"] = nm
    for r in runs:
        if seen[r["_new_run"]] > 1:
            r["_new_run"] += "_" + r["_name"][-8:]
            r["confidence"] = "low"
            r["note"] += "；仍有重名，需人工命名"
        r["suggested_new_path"] = "runs/{}/train/".format(r["_new_run"])
    return {r["old_path"].rstrip("/"): r for r in runs}


# ---------------------------------------------------------------- results/

RES_N = "results/forecasting/ntu120_label"
RES_I = "results/forecasting/interhuman"
DATA_DIRS = OrderedDict([
    (RES_N + "/ntu2p_xyz_seq_cache", ("cache", "data/caches/ntu2p_xyz_seq_original/", "NTU2P 原协议完整序列 xyz 缓存；NTU2PForecast 软链接指向此处")),
    (RES_N + "/ntu2p_xyz_seq_cache_subjval", ("cache", "data/caches/ntu2p_xyz_seq_subjval/", "NTU2P 受试者留出 H-val 缓存；NTU2PForecast 软链接指向此处")),
    (RES_N + "/ntu2p_diffusion_o10_p50_xyz_cache", ("cache", "data/caches/ntu2p_diffusion_xyz_o10p50/", "rot6d 扩散协议的 xyz 缓存（direct xyz reference 训练用）")),
    (RES_N + "/ntu2p_diffusion_o10_p50_xyz_cache_smoke", ("cache", "data/caches/ntu2p_diffusion_xyz_o10p50_smoke/", "smoke 缓存，可考虑删除")),
    (RES_N + "/xyz_cache_len60_o20_p40", ("cache", "data/caches/ntu120_xyz_w60o20p40/", "旧协议 xyz 缓存（xyz_* 与分类器默认值）")),
    (RES_N + "/xyz_cache_len60_o20_p40_opt_split", ("cache", "data/caches/ntu120_xyz_w60o20p40_optsplit/", "旧协议调参用 train/val 划分")),
    (RES_N + "/ntu2p_retrieval_bank", ("cache", "data/banks/ntu2p_retrieval_bank/", "v2 A3/A7 检索库（eval_ntu2p_v2 DEFAULT_RETRIEVAL_BANK）")),
    (RES_N + "/ntu2p_subjval", ("manifest", "data/manifests/ntu2p_subjval/", "受试者留出 manifest（含构建日志）；NTU2PForecast 已复制同 md5 副本")),
    (RES_N + "/ntu2p_trackb/subjval/folds", ("manifest", "data/folds/ntu2p_trackb_subjval/", "交叉拟合 3 折 manifest+缓存（v2fold* 训练输入）")),
    (RES_N + "/ntu2p_trackb/original/folds", ("manifest", "data/folds/ntu2p_trackb_original/", "原协议 3 折 manifest+缓存（未找到对应训练 run）")),
    (RES_N + "/ntu2p_trackb/subjval/oof_bank.pt", ("cache", "data/banks/ntu2p_trackb_subjval/oof_bank.pt", "Track B OOF 残差库（trackb main 训练输入，由 v2fold 生成）")),
    (RES_N + "/ntu2p_trackb/subjval/insample_bank_s0.pt", ("cache", "data/banks/ntu2p_trackb_subjval/insample_bank_s0.pt", "Track B 样本内残差库（trackb insample 训练输入）")),
    (RES_N + "/ntu2p_diffusion_o10_p50_phase0_gates/manifest_seed0.json", ("manifest", "data/manifests/ntu2p_original/manifest_seed0.json", "NTU2P 原协议 manifest（几乎所有 NTU2P 代码的默认值）；NTU2PForecast 已复制同 md5 副本")),
])

MANUAL_EVAL = {
    "ntu2p_v2_fd2_test_review": ("save/forecasting/ntu120_label/ntu2p_v2_A6-F-A5f0.05-A4-GH0.5-FD2_s0_10000",
                                 "无 checkpoint 字段；按目录名 v2_FD2 与 AGENTS「单权重可视化用 s0」推断为 FD2 原协议 s0 的 test 审查图"),
}
EXP_RULES = [  # (相对 results/forecasting/<ds>/ 的顶层名正则, 实验名, 项目线)
    (r"ntu2p_articulation_stage(\d)", r"ntu2p-articulation-stage\1", "NTU2P"),
    (r"ntu2p_final_10k", "ntu2p-final-10k", "NTU2P"),
    (r"ntu2p_lr_ema", "ntu2p-lr-ema", "NTU2P"),
    (r"ntu2p_root_inter", "ntu2p-root-inter", "NTU2P"),
    (r"ntu2p_v2_screen", "ntu2p-v2-screen", "NTU2P"),
    (r"ntu2p_v2subj_screen", "ntu2p-v2subj-screen", "NTU2P"),
    (r"ntu2p_v2_final_gh", "ntu2p-v2-final-gh", "NTU2P"),
    (r"ntu2p_v2_fd2_test_review", "ntu2p-v2-fd2-test-review", "NTU2P"),
    (r"ntu2p_weekly_20261012", "ntu2p-weekly-report", "NTU2P"),
    (r"ntu2p_trackb", "ntu2p-trackb-resdiff", "NTU2P"),
    (r"ntu2p_graphdiff_research", "ntu2p-graphdiff-research", "NTU2P"),
    (r"ntu2p_graphdiff", "ntu2p-graphdiff", "NTU2P"),
    (r"ntu2p_jitflow", "ntu2p-jitflow", "NTU2P"),
    (r"ntu2p_subjval", "ntu2p-subjval-split", "NTU2P"),
    (r"ntu2p_diffusion_o10_p50_.*", "ntu2p-regennet-diffusion", "NTU2P"),
    (r"ntu2p_cross_person_.*", "ntu2p-cross-person-attn", "NTU2P"),
    (r"ntu2p_residual_refiner_.*", "ntu2p-residual-refiner", "NTU2P"),
    (r"ntu2p_independent_.*", "ntu2p-single-person-baseline", "NTU2P"),
    (r"phase6d_.*", "cmdm-phase6d-distance", "CMDM"),
    (r"phase6_.*", "cmdm-phase6", "CMDM"),
    (r"phase7_.*", "cmdm-phase7-videos", "CMDM"),
    (r"p4_label_swap.*", "cmdm-p4-label-swap", "CMDM"),
    (r"xyz_loss_optimal.*", "ntu-xyz-loss-search", "NTU旧协议"),
    (r"xyz_loss_.*", "ntu-xyz-loss", "NTU旧协议"),
    (r"xyz_transformer_.*", "ntu-xyz-transformer", "NTU旧协议"),
    (r"xyz_redesign_.*", "ntu-xyz-redesign", "NTU旧协议"),
    (r"p5_main_.*|p5_aggregate_smoke", "ih-p5-main", "InterHuman"),
    (r"p5_ablation_.*", "ih-p5-ablation", "InterHuman"),
    (r"p6_.*", "ih-p6-qualitative", "InterHuman"),
    (r"p7_.*", "ih-p7-xyz", "InterHuman"),
    (r"p8_.*", "ih-p8-official-somoformer", "InterHuman"),
    (r"p9_.*", "ih-p9", "InterHuman"),
    (r"chi3d_smoke", "upstream-chi3d-sample-smoke", "其它"),
]
# 跨 run 的汇总/页面类文件名（不归到 run）
PAGE_PAT = re.compile(r"(summary|leaderboard|decision|final|equivalence|review|weekly|tables|selection|cases|report|bootstrap|fig\d|error_vs_horizon|joint_traj|\.html$|\.md$|\.png$|\.mp4$|\.gif$|\.jpg$|sheets|videos|qualitative)", re.I)


STOP = {"sampling", "review", "eval", "summary", "driver", "analysis", "diag", "repro", "request", "structural",
        "oracle", "finetune", "residual", "subject", "all12", "error", "joint", "cases", "selection"}


def exp_of(top):
    for pat, name, track in EXP_RULES:
        if re.fullmatch(pat, top):
            return re.sub(pat, name, top) if "\\" in name else name, track
    return "misc-" + h(top), "其它"


def tokens(name):
    stem = name
    for ext in (".json", ".pt", ".log", ".txt", ".png", ".mp4", ".md", ".csv", ".yaml", ".npy", ".jsonl"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    return stem.split("_")


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    save_rows = enumerate_save()
    runmap = assign_run_names(save_rows)
    run_by_name = {}
    for k, r in runmap.items():
        run_by_name.setdefault(os.path.basename(k), []).append(k)
    # save 中非 run（无 args 的检查/评价目录）
    for r in save_rows:
        if r["kind"] == "run":
            continue
        refs = r["_refs"]
        ds = r["old_path"].split("/")[2] if r["old_path"].startswith("save/forecasting") else "interhuman"
        if len(refs) == 1:
            target = next(iter(refs))
            if target in runmap:
                r["suggested_new_path"] = "runs/{}/eval/{}/".format(runmap[target]["_new_run"], r["_name"])
                r["note"] = ("；" if r["note"] else "") .join([r["note"], "save 内的评价目录，checkpoint 字段指向 " + target]) if r["note"] else "save 内的评价目录，checkpoint 字段指向 " + target
                r["confidence"] = "high"
                continue
            r["note"] += "；checkpoint 指向不存在的 run " + target
        r["kind"] = "other"
        r["confidence"] = "medium"
        r["_exp_group"] = r["experiment_group"]
        r["note"] = (r["note"] + "；" if r["note"] else "") + "无 args.json 的检查/汇总输出" + ("（引用 {} 个 run）".format(len(refs)) if refs else "")

    res_rows = []

    def eval_row(path, run_key, tag, conf, basis, top):
        rr = runmap[run_key]
        isdir = os.path.isdir(path)
        name = os.path.basename(path)
        tgt = "runs/{}/eval/{}/".format(rr["_new_run"], tag) if isdir else "runs/{}/eval/{}/{}".format(rr["_new_run"], tag, name)
        res_rows.append(OrderedDict(old_path=rel(path) + ("/" if isdir else ""), kind="eval", size_bytes=size_of(path),
                                    created_date=min_mtime(path), project_track=rr["project_track"],
                                    experiment_group=rr["experiment_group"], config=rr["config"],
                                    split_or_dataset=rr["split_or_dataset"], seed=rr["seed"], has_checkpoint="",
                                    suggested_new_path=tgt, confidence=conf, note=basis, _top=top))

    exp_dates = defaultdict(list)

    def exp_row(path, top, kind, conf, basis, inner):
        group, track = exp_of(top)
        isdir = os.path.isdir(path)
        res_rows.append(OrderedDict(old_path=rel(path) + ("/" if isdir else ""), kind=kind, size_bytes=size_of(path),
                                    created_date=min_mtime(path), project_track=track, experiment_group=group, config="",
                                    split_or_dataset="", seed="", has_checkpoint="", suggested_new_path="@EXP@" + group + "@" + inner + ("/" if isdir else ""),
                                    confidence=conf, note=basis, _top=top))
        exp_dates[group].append(min_mtime(path))

    def data_row(path, kind, target, note, top):
        res_rows.append(OrderedDict(old_path=rel(path) + ("/" if os.path.isdir(path) else ""), kind=kind, size_bytes=size_of(path),
                                    created_date=min_mtime(path), project_track="NTU2P" if "ntu2p" in path else "NTU旧协议",
                                    experiment_group="data", config="", split_or_dataset="", seed="", has_checkpoint="",
                                    suggested_new_path=target, confidence="high", note=note, _top=top))

    def is_collection(path):
        kids = [os.path.join(path, c) for c in os.listdir(path)]
        single_json = sum(1 for k in kids if os.path.isfile(k) and k.endswith(".json") and len(json_refs(k)) == 1)
        sub_with_refs = sum(1 for k in kids if os.path.isdir(k) and refs_of(k))
        return single_json >= 1 or sub_with_refs >= 1

    def handle(path, top, inner, tagbase):
        """inner 为相对 top 的路径（用于实验目录内的层级）；tagbase 为 eval 子目录名。"""
        r = rel(path)
        for dpath, (kind, target, note) in DATA_DIRS.items():
            if r == dpath:
                data_row(path, kind, target, note, top)
                return
        # 含 data 的目录要继续向下拆
        contains_data = any(d.startswith(r + "/") for d in DATA_DIRS)
        refs = refs_of(path)
        if os.path.isfile(path):
            if len(refs) == 1:
                k = next(iter(refs))
                if k in runmap:
                    eval_row(path, k, tagbase, "high", "json checkpoint 字段 → " + k, top)
                    return
            kind = "page" if (PAGE_PAT.search(os.path.basename(path)) or len(refs) > 1) else "other"
            exp_row(path, top, kind, "high" if len(refs) != 1 else "low", "跨 run 汇总（引用 {} 个 run）".format(len(refs)) if len(refs) > 1 else ("无 run 引用" if not refs else "引用的 run 不存在: " + next(iter(refs))), inner)
            return
        if not contains_data:
            if len(refs) == 1:
                k = next(iter(refs))
                if k in runmap:
                    eval_row(path, k, tagbase, "high" if not PAGE_PAT.search(os.path.basename(path)) else "medium",
                             "目录内 json checkpoint 字段全部指向 " + k, top)
                    return
            if not refs or not is_collection(path):
                has_page = any(PAGE_PAT.search(os.path.basename(f)) for f in walk_files(path))
                kind = "page" if (has_page or len(refs) > 1) else "other"
                if "copy_last" in path:
                    kind = "eval"
                exp_row(path, top, kind, "high" if not refs else "medium",
                        "跨 run 汇总/对比目录（引用 {} 个 run）".format(len(refs)) if refs else "无 run 引用", inner)
                return
        # 递归：按文件归属
        kids = sorted(os.listdir(path))
        single = {}
        for c in kids:
            p = os.path.join(path, c)
            if os.path.isfile(p) and c.endswith(".json"):
                rr = json_refs(p)
                if len(rr) == 1 and next(iter(rr)) in runmap:
                    single[c] = next(iter(rr))
        sub_tag = tagbase
        for c in kids:
            p = os.path.join(path, c)
            if os.path.isfile(p) and c not in single and not json_refs(p) and rel(p) not in DATA_DIRS:
                # 同目录前缀匹配：文件名与某个单 run json 的公共前缀（按 _ 分词）最长且唯一
                tk = tokens(c)
                best, cands = 0, set()
                for j, k in single.items():
                    n = lcp(tk, tokens(j))
                    if n > best:
                        best, cands = n, {k}
                    elif n == best and n > 0:
                        cands.add(k)
                ok = best >= 2 or (best == 1 and (re.search(r"\d", tk[0]) or tk[0] not in STOP))
                if ok and len(cands) == 1 and not re.match(r"(driver|summary|review|batch|run_)", c):
                    k = next(iter(cands))
                    eval_row(p, k, sub_tag, "medium", "文件名前缀与同目录评价 json 一致 → " + k, top)
                    continue
            handle(p, top, os.path.join(inner, c), sub_tag + "_" + c if os.path.isdir(p) else sub_tag)

    for ds_dir in (RES_N, RES_I):
        base = os.path.join(ROOT, ds_dir)
        names = sorted(os.listdir(base))
        ds_runs = {os.path.basename(k): k for k in runmap if ("/" + ds_dir.split("/")[-1] + "/") in ("/" + k + "/") or k.startswith("save/forecasting/" + ds_dir.split("/")[-1])}
        for top in names:
            p = os.path.join(base, top)
            # 名字以 run 名开头 → 该 run 的评价
            cand = sorted([n for n in ds_runs if top == n or top.startswith(n + "_") or top.startswith(n + ".")], key=len, reverse=True)
            if cand:
                k = ds_runs[cand[0]]
                suffix = top[len(cand[0]):].lstrip("_.") or "results"
                refs = refs_of(p)
                conf = "high"
                note = "目录名以 run 名开头"
                if refs and set(refs) != {k}:
                    conf = "medium"
                    note += "；json 另引用 " + ",".join(sorted(os.path.basename(x) for x in refs if x != k))
                tag = re.sub(r"\.json$", "", suffix)
                if os.path.isfile(p):
                    eval_row(p, k, "results", conf, note, top)
                else:
                    eval_row(p, k, tag, conf, note, top)
                continue
            refs = refs_of(p)
            if top in MANUAL_EVAL:
                k, why = MANUAL_EVAL[top]
                eval_row(p, k, re.sub(r"^ntu2p_", "", top), "medium", why, top)
                continue
            if len(refs) == 1 and next(iter(refs)) in runmap and os.path.isdir(p) and not any(d.startswith(rel(p) + "/") for d in DATA_DIRS):
                k = next(iter(refs))
                n = lcp(top.split("_"), os.path.basename(k).split("_"))
                tag = "_".join(top.split("_")[n:]) or top
                eval_row(p, k, tag, "high", "目录内 json checkpoint 字段全部指向 " + k, top)
                continue
            tag = re.sub(r"^ntu2p_", "", top)
            handle(p, top, top if not any(re.fullmatch(pt, top) for pt, _, _ in EXP_RULES[:14]) else "", tag)
    handle(os.path.join(ROOT, "results/chi3d_smoke"), "chi3d_smoke", "", "chi3d_smoke")

    # 实验目录日期 = 该组最早文件日期
    exp_date = {g: min(ds) for g, ds in exp_dates.items()}
    for r in res_rows + save_rows:
        sp = r["suggested_new_path"]
        if sp.startswith("@EXP@"):
            g, inner = sp[5:].split("@", 1)
            inner = inner.lstrip("/")
            r["suggested_new_path"] = "experiments/{}_{}/{}".format(exp_date[g], g, inner)
    others = [r for r in save_rows if r["kind"] == "other" and not r["suggested_new_path"]]
    if others:
        d0 = min(r["created_date"] for r in others)
        for r in others:
            # InterHuman 阶段性 sanity/smoke 输出（无 args.json），合并为一个实验目录
            r["experiment_group"] = "ih-sanity-checks"
            r["suggested_new_path"] = "experiments/{}_ih-sanity-checks/{}/".format(d0, r["_name"])

    # 输出
    cols = ["old_path", "kind", "size_bytes", "created_date", "project_track", "experiment_group", "config",
            "split_or_dataset", "seed", "has_checkpoint", "suggested_new_path", "confidence", "note"]
    all_rows = save_rows + res_rows
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    # 覆盖性检查：results 每个文件恰被一行覆盖
    covered = Counter()
    res_files = [rel(f) for d in ("results",) for f in walk_files(os.path.join(ROOT, d))]
    prefixes = [r["old_path"] for r in res_rows]
    pset_dirs = sorted([p for p in prefixes if p.endswith("/")], key=len, reverse=True)
    pset_files = set(p for p in prefixes if not p.endswith("/"))
    uncovered, multi = [], []
    for f in res_files:
        hits = (1 if f in pset_files else 0) + sum(1 for d in pset_dirs if f.startswith(d))
        if hits == 0:
            uncovered.append(f)
        elif hits > 1:
            multi.append(f)
    targets = Counter(r["suggested_new_path"] for r in all_rows)
    clashes = [t for t, c in targets.items() if c > 1]
    stats = dict(n_save_rows=len(save_rows), n_res_rows=len(res_rows), uncovered=uncovered[:50], n_uncovered=len(uncovered),
                 n_multi=len(multi), multi=multi[:20], clashes=clashes[:50], n_clashes=len(clashes))
    json.dump(stats, open(OUT_JSON, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
