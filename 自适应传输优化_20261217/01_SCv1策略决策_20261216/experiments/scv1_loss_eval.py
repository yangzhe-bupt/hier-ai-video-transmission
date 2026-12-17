"""SCV1 controlled packet-loss experiment (Gemini round-2 design).

Compares 4 arms under identical loss traces on real video GOPs:
  Arm0 no-protection (base 6 pkts + 5 groups x3 = 21 pkts)
  Arm1 layered-no-FEC (drop lost packets; enhancement missing codes -> neutral 0)
  Arm2 equal-byte BL+FEC (RS parity packets protect base; byte budget = Arm0)
  Arm3 equal-byte UEP (base high protection + top-1 enhancement group low protection)

Metrics: R_dec (GOP decodable iff base fully recovered after FEC),
conditional PSNR on decodable GOPs, end-to-end PSNR with freeze-frame fallback.
LPIPS is NOT computed (no AlexNet weights locally); explicitly omitted.
"""
import sys, json, math, csv, time, os
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3] / "论文复现" / "模型交接" / "SCV1_1Mbps_20261212"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scalable.runtime import configure, sha256
configure()
from scalable.model import load_model
from scalable.packets import codes, HEADER, IP_UDP_BYTES
import rs_fec

import cv2

torch.set_num_threads(4)
DEVICE = "cpu"
PER_PACKET_CODES = (1200 - HEADER.size - IP_UDP_BYTES) * 8 // 6  # 1508
BASE_N = 6           # base layer packets
ENH_PER_GROUP = 3    # packets per enhancement group
GROUPS = 5


def read_gop_yuv(path, start_frame, target=24):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    idxs = [int(math.floor((start_frame + t) * fps / target + 1e-6)) for t in range(4)]
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if not ok:
            cap.release()
            return None, None
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, idxs


def preprocess(frames):
    """Aspect-preserving resize to 256x256 with zero letterbox + valid mask."""
    out = np.zeros((4, 256, 256, 3), dtype=np.float32)
    mask = np.zeros((4, 256, 256), dtype=bool)
    for t, fr in enumerate(frames):
        h, w = fr.shape[:2]
        s = min(256 / w, 256 / h)
        nw, nh = int(round(w * s)), int(round(h * s))
        rs = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        x0, y0 = (256 - nw) // 2, (256 - nh) // 2
        out[t, y0:y0 + nh, x0:x0 + nw] = rs.astype(np.float32) / 255.0
        mask[t, y0:y0 + nh, x0:x0 + nw] = True
    return out, mask


def psnr(a, b, mask):
    d = (a - b)[mask]
    mse = float(np.mean(d * d))
    if mse <= 1e-12:
        return 99.0
    return 10 * math.log10(1.0 / mse)


def codes_to_blocks(codes_flat, n_blocks, block_len):
    """Split a flat code array into n_blocks fixed-size uint8 blocks (zero-padded)."""
    blocks = []
    for i in range(n_blocks):
        seg = codes_flat[i * block_len:(i + 1) * block_len]
        b = np.zeros(block_len, dtype=np.uint8)
        b[:len(seg)] = seg
        blocks.append(b)
    return blocks


def blocks_to_codes(blocks, total):
    return np.concatenate(blocks)[:total]


def ge_trace(n, mean_loss, burst_len, seed):
    """Gilbert-Elliott 2-state: r=1/burst_len, p chosen for target steady loss."""
    rng = np.random.default_rng(seed)
    r = 1.0 / burst_len
    p = mean_loss * r / (1 - mean_loss)  # pi_B = p/(p+r) = mean_loss
    state = 0  # 0 Good, 1 Bad
    loss = np.zeros(n, dtype=bool)
    for i in range(n):
        if state == 0:
            if rng.random() < p:
                state = 1
        else:
            if rng.random() < r:
                state = 0
        loss[i] = (state == 1)
    return loss


def iid_trace(n, mean_loss, seed):
    return np.random.default_rng(seed).random(n) < mean_loss


NEUTRAL_CODE = 32  # -1 + 32*(2/63) = +0.0159, dequant-neutral; matches SCV1 receive() masked_fill(0)


def simulate_gop(base_codes, enh_codes, loss_vec, arm):
    """Equal-byte 4-arm simulation on 21 packet slots. loss_vec: 21 bool (True=packet lost).
    All arms spend exactly 21 slots; FEC parity slots are paid by removing enhancement slots.
    Returns (decodable, base_codes_recon_or_None, enh_codes_recon, detail)."""
    base_total = len(base_codes)
    base_block_len = math.ceil(base_total / BASE_N)
    base_blocks = codes_to_blocks(base_codes, BASE_N, base_block_len)

    enh_total = len(enh_codes)
    per_group_codes = enh_total // GROUPS
    enh_block_len = math.ceil(per_group_codes / ENH_PER_GROUP)
    enh_blocks = []  # 15 blocks (5 groups x 3)
    for g in range(GROUPS):
        seg = enh_codes[g * per_group_codes:(g + 1) * per_group_codes]
        enh_blocks.extend(codes_to_blocks(seg, ENH_PER_GROUP, enh_block_len))

    n_enh = GROUPS * ENH_PER_GROUP  # 15
    assert len(loss_vec) == BASE_N + n_enh == 21

    # ---------- base layer recovery ----------
    base_present = ~loss_vec[:BASE_N]  # slots 0..5
    if arm in ("Arm2", "Arm3"):
        m = 2  # RS parity slots 6,7
        all_blocks, _ = rs_fec.encode(base_blocks, m)  # 6 data + 2 parity
        present = list(base_present) + list(~loss_vec[BASE_N:BASE_N + m])
        recovered = rs_fec.decode(all_blocks, present, BASE_N, base_block_len)
        decodable = recovered is not None
        base_recon = blocks_to_codes(recovered, base_total) if decodable else None
        enh_slot_loss = loss_vec[BASE_N + m:]  # 13 slots for enhancement
    else:
        decodable = bool(base_present.all())
        base_recon = base_codes.copy() if decodable else None
        enh_slot_loss = loss_vec[BASE_N:]  # 15 slots

    # ---------- enhancement reconstruction ----------
    enh_recon = np.full(enh_total, NEUTRAL_CODE, dtype=np.uint8)

    def write_enh_block(j, keep=True):
        if keep and j < n_enh:
            s = j * enh_block_len
            e = min(s + enh_block_len, enh_total)
            if s < enh_total:
                enh_recon[s:e] = enh_blocks[j][:e - s]

    if arm == "Arm0":
        # fine-grained: lost packet -> that block neutral
        for j in range(min(len(enh_slot_loss), n_enh)):
            write_enh_block(j, keep=not enh_slot_loss[j])
        grp0_protected = False
    elif arm == "Arm1":
        # layered: any packet lost in a group -> whole group neutral (semantic truncation)
        for g in range(GROUPS):
            grp_loss = enh_slot_loss[g * ENH_PER_GROUP:(g + 1) * ENH_PER_GROUP]
            keep = len(grp_loss) > 0 and not grp_loss.any()
            for k in range(ENH_PER_GROUP):
                write_enh_block(g * ENH_PER_GROUP + k, keep=keep)
        grp0_protected = False
    elif arm == "Arm2":
        # base protected; enhancement carries first 13 slots (groups 0-3 fully + group4 first packet)
        for j in range(min(len(enh_slot_loss), n_enh)):
            write_enh_block(j, keep=not enh_slot_loss[j])
        grp0_protected = False
    elif arm == "Arm3":
        # UEP: additionally RS-protect enhancement group0 (3 data + 1 parity) using slot 21-1;
        # group0 data in slots 0..2 of enhancement region, parity in slot 3; groups1-3 in slots 4..12
        if len(enh_slot_loss) >= 13:
            g0 = enh_blocks[0:3]
            g0_present = ~enh_slot_loss[0:3]
            g0_par_present = not enh_slot_loss[3]  # parity in enh slot index 3
            g0_all, _ = rs_fec.encode(g0, 1)
            g0_rec = rs_fec.decode(g0_all, list(g0_present) + [g0_par_present], 3, enh_block_len)
            if g0_rec is not None:
                for k in range(3):
                    s = k * enh_block_len
                    e = min(s + enh_block_len, per_group_codes)
                    enh_recon[s:e] = g0_rec[k][:e - s]
            # groups 1-3 data (9 blocks: indices 3..11) carried in enhancement slots 4..12
            for j in range(4, 13):
                idx = j - 1  # slot 4 -> block 3, ..., slot 12 -> block 11
                if idx < n_enh:
                    write_enh_block(idx, keep=not enh_slot_loss[j])
        grp0_protected = True
    else:
        raise ValueError(arm)

    return decodable, base_recon, enh_recon, dict(base_present=list(map(bool, base_present)), grp0_protected=grp0_protected)


def code_to_value(a):
    return -1.0 + torch.from_numpy(a).float() * (2.0 / 63)


def main():
    limit_videos = int(__import__("os").environ.get("LIMIT_VIDEOS", "3"))
    gops_per_video = int(__import__("os").environ.get("GOPS_PER_VIDEO", "4"))
    video_dir = Path(os.environ.get("PING_VIDEO_DIR", "assets"))
    videos = [
        ("sample", video_dir / "sample.mp4"),
        ("Johnny", video_dir / "Johnny.y4m"),
        ("FourPeople", video_dir / "FourPeople.y4m"),
    ][:limit_videos]

    card = json.loads((REPO / "weights/model_card.json").read_text(encoding="utf-8"))
    wpath = REPO / "weights/scv1_common16_6bit_epoch15.pt"
    assert sha256(wpath) == card["sha256"]
    model, saved = load_model(wpath, DEVICE)
    model.eval()

    # Collect real GOP features once
    gops = []
    for name, path in videos:
        if not Path(path).exists():
            print("skip missing", name, path, flush=True)
            continue
        # y4m via cv2 may work; try
        for gi in range(gops_per_video):
            frames, _ = read_gop_yuv(path, gi * 4)
            if frames is None:
                break
            rgb, mask = preprocess(frames)
            x = torch.from_numpy(rgb).permute(0, 3, 1, 2).unsqueeze(0).float()
            with torch.no_grad():
                base, enh, _ = model.encode_features(x)
            gops.append(dict(name=name, gi=gi, x=x, mask=mask,
                             base_codes=codes(base), enh_codes=codes(enh),
                             base=torch.from_numpy(codes(base)).reshape(1, 1, 32, 16, 16),
                             enh=torch.from_numpy(codes(enh)).reshape(1, 3, 32, 16, 16)))
    print("collected GOPs:", len(gops), [g["name"] for g in gops], flush=True)
    if not gops:
        print("NO GOPs; abort"); return

    # loss scenarios
    scenarios = [
        ("iid05", iid_trace(21, 0.05, 1)),
    ]
    scenarios = []
    for tag, fn, args in [
        ("iid05", iid_trace, (0.05,)), ("iid10", iid_trace, (0.10,)), ("iid20", iid_trace, (0.20,)),
        ("ge10_b4", ge_trace, (0.10, 4)), ("ge20_b4", ge_trace, (0.20, 4)),
    ]:
        scenarios.append((tag, fn, args))

    results = []
    n_seeds = int(__import__("os").environ.get("N_SEEDS", "3"))
    arms = ["Arm0", "Arm1", "Arm2", "Arm3"]
    for tag, fn, args in scenarios:
        for arm in arms:
            dec_flags, cond_psnr = [], []
            for seed in range(n_seeds):
                # per-GOP trace; same trace reused across arms within a seed for pairing
                for g in gops:
                    tr = fn(21, *args, seed=seed + g["gi"] * 101)
                    dec, bre, ere, _ = simulate_gop(g["base_codes"], g["enh_codes"], tr, arm)
                    if bre is None:
                        dec_flags.append(0)
                        # Freeze-frame end-to-end PSNR is intentionally NOT reported:
                        # first-frame repetition overstates quality. We report R_dec and freeze_ratio instead.
                        continue
                    dec_flags.append(1)
                    bv = code_to_value(bre).reshape(1, 1, 32, 16, 16)
                    ev = code_to_value(ere).reshape(1, 3, 32, 16, 16)
                    with torch.no_grad():
                        out = model.decode_features(bv, ev, GROUPS)
                    rec = out[0][0].numpy().transpose(0, 2, 3, 1)
                    gt = g["x"][0].numpy().transpose(0, 2, 3, 1)
                    cond_psnr.append(psnr(rec, gt, g["mask"]))
            r_dec = float(np.mean(dec_flags))
            results.append(dict(scenario=tag, arm=arm, n=len(dec_flags), R_dec=round(r_dec, 4),
                                freeze_ratio=round(1 - r_dec, 4),
                                cond_psnr_mean=round(float(np.mean(cond_psnr)), 3) if cond_psnr else None,
                                cond_n=len(cond_psnr)))
            print(tag, arm, "R_dec", round(r_dec, 3), "condPSNR", results[-1]["cond_psnr_mean"], flush=True)

    (Path(__file__).resolve().parents[1] / "results" / "loss_curve.json").write_text(
        json.dumps(dict(videos=[v[0] for v in videos], gops=len(gops), seeds=n_seeds, results=results),
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE loss_curve.json", flush=True)


if __name__ == "__main__":
    main()
