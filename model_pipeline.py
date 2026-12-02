#!/usr/bin/env python3
"""AmrChannelGNN — modelling, read-outs and result tables.

GENERATED FILE. Produced from the study notebook by tools_make_model_pipeline.py;
the modelling logic is unchanged from the run that produced the published
numbers. Edit the notebook and regenerate rather than patching this file.

Inputs are the artifacts of stages 01-05. Outputs are the CSV tables that
stage 07 turns into the report.
"""
from __future__ import annotations

import argparse as _argparse, os as _os, sys as _sys

_ap = _argparse.ArgumentParser()
_ap.add_argument("--work-dir", required=True)
_ap.add_argument("--results-dir", required=True)
_ap.add_argument("--antibiotic", default="CIP")
_ap.add_argument("--seeds", default="0,1,2,3,4")
_ap.add_argument("--epochs", type=int, default=2000)
_ap.add_argument("--patience", type=int, default=400)
_ap.add_argument("--point-pooling", default="pooled",
                 choices=["pooled", "pooled_one", "allele"])
_ap.add_argument("--channel-mode", default="mechanism",
                 choices=["mechanism", "single"])
_ap.add_argument("--mutation-mode", default="none", choices=["none", "all"])
_ap.add_argument("--family-mode", default="down", choices=["down", "updown"],
                 help="updown adds cds -> gene_family, so a family node is "
                      "aggregated FROM its member alleles and the next layer "
                      "pushes it back down: a two-hop allele -> family -> "
                      "allele path. With 'down' the only encoder relation "
                      "gives each CDS exactly one neighbour, so GATv2's "
                      "softmax runs over a single element and attention is "
                      "the identity.")
_ap.add_argument("--bootstrap", type=int, default=2000)
_A = _ap.parse_args()

_W = _A.work_dir
sample_dir = _W + "/"
master_graph = _os.path.join(_W, "carriage_graph.graphml")
metadata_file = _os.path.join(_W, "metadata.csv")
map_sample_id_to_isolate = _os.path.join(_W, "sample_isolate.csv")
node_vec_file = _os.path.join(_W, "node_vectors.json")
mutation_vec = _os.path.join(_W, "mutation_vectors.json")
cluster_gene = _os.path.join(_W, "clusters_to_seqhashes.json")
amrfinder_tsv = _os.path.join(_W, "amrfinder_output.tsv")
antibiotic = _A.antibiotic
train_samples = _os.path.join(_W, f"train_sample_accessions_{antibiotic}.json")
test_samples = _os.path.join(_W, f"test_sample_accessions_{antibiotic}.json")
USE_ALL_DRUGS = True


# Cell 1 — SCHEMA  (giữ nguyên như bản gốc)
import json
import warnings

# Cảnh báo MONG ĐỢI, không phải lỗi: trong encoder, `mutation` và `gene_family`
# chỉ đóng vai NGUỒN (chúng truyền tin VÀO cds), nên PyG báo rằng biểu diễn của
# chúng không được cập nhật. Đúng thiết kế — chúng là đầu vào cố định.
warnings.filterwarnings("ignore", message=".*do not occur as destination type.*")
import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv, HeteroConv, MessagePassing
from dataclasses import dataclass, field

# Từ vựng kênh lấy ĐÚNG theo bản thể Resistance Mechanism của CARD, để khi
# chạy RGI thật thì cột `Resistance Mechanism` ghép thẳng vào không cần map.
# Khác bản cũ ở ba chỗ:
#   · 'target' tách làm ba — CARD phân biệt target alteration (gyrA S83L),
#     target replacement (sul, dfr: enzyme thay thế không nhạy thuốc) và
#     target protection (qnr, tet(M): protein che chở đích). Ba cơ chế này có
#     hành vi liều lượng khác hẳn nhau, gộp lại là mất thông tin.
#   · thêm 'absence' — kháng do MẤT gene (nfsA/nfsB, uhpT/glpT, mất porin).
#     CARD gọi là 'resistance by absence'.
#   · tách 'background' khỏi 'unknown'. Đây KHÔNG phải đổi tên cho đẹp:
#     'background' = gene đọc được tên nhưng không phải yếu tố kháng thuốc
#     (phần lớn bộ gen), 'unknown' = tên không đọc được nên chưa kết luận
#     được. Hai thứ này cần hành động khác nhau, gộp lại thì không biết
#     99% 'unknown' của lần chạy trước là thiếu chú giải hay là bộ gen nền.
CHANNELS = (
    "inactivation", "efflux",
    "target_alteration", "target_replacement", "target_protection",
    "permeability", "absence",
    "background", "unknown",
)
# ĐÃ BỎ 'expression'. Nó rỗng ở mọi lần chạy thật (0 cạnh), vì ba lý do chồng
# lên nhau, và chỉ lý do thứ ba mới là lý do thật:
#   1. Không quy tắc nào gán nó làm KÊNH — bản thể của CARD phân loại theo
#      "protein làm gì", nên ampC quá biểu hiện vẫn là inactivation, marR/soxR
#      vẫn là efflux. 'expression' chỉ còn ý nghĩa như một KIỂU BẰNG CHỨNG.
#   2. AMRFinder chỉ phát ra Subtype AMR hoặc POINT, không bao giờ phát
#      'expression'.
#   3. Đồ thị dựng từ CDS. Đột biến promoter là LIÊN GENE, không thuộc CDS nào,
#      nên ampC −42C>T không thể biểu diễn được bằng dữ liệu hiện có. Kênh này
#      rỗng vì cơ chế đó nằm ngoài tầm nhìn của dữ liệu, không phải vì mô hình.
# Phần điều hoà thì KHÔNG mất: acrR_G28R, marR_S3N, soxR_R20H đều có trong
# danh mục POINT và đã thành nút POINT::, nằm ở kênh 'efflux' — đúng chỗ tác
# dụng của chúng.
# Thêm lại khi nào có gọi biến thể vùng liên gene ngược dòng ampC.
CHANNEL_IX = {c: i for i, c in enumerate(CHANNELS)}
SIR_TO_ORDINAL = {"S": 0, "I": 1, "R": 2}
MISSING = -1

@dataclass
class Cohort:
    samples: list[str]
    cds: list[str]
    mutations: list[str]
    families: list[str]
    drugs: list[str]
    sample_cds: list[tuple[str, str, float]]
    cds_mutation: list[tuple[str, str]]
    cds_family: list[tuple[str, str]]
    mutation_family: list[tuple[str, str]]
    cds_channel: dict[str, str]
    cds_feat: np.ndarray
    mutation_feat: np.ndarray
    family_feat: np.ndarray
    labels: dict[tuple[str, str], str]
    clade: dict[str, str]
    breakpoint_std: dict[tuple[str, str], str] = field(default_factory=dict)

def _index(ids: list[str]) -> dict[str, int]:
    return {v: i for i, v in enumerate(ids)}

def _edge_index(pairs, src_ix, dst_ix) -> torch.Tensor:
    if not pairs:
        return torch.zeros(2, 0, dtype=torch.long)
    s = [src_ix[a] for a, b in pairs]
    d = [dst_ix[b] for a, b in pairs]
    return torch.tensor([s, d], dtype=torch.long)

def to_hetero_data(co: Cohort) -> HeteroData:
    s_ix, c_ix = _index(co.samples), _index(co.cds)
    m_ix, f_ix = _index(co.mutations), _index(co.families)
    d_ix = _index(co.drugs)

    global USE_MUTATION_NODES
    USE_MUTATION_NODES = len(co.mutations) > 0

    data = HeteroData()
    data["sample"].x = torch.ones(len(co.samples), 1)
    data["cds"].x = torch.as_tensor(co.cds_feat, dtype=torch.float)
    data["gene_family"].x = torch.as_tensor(co.family_feat, dtype=torch.float)
    if USE_MUTATION_NODES:
        data["mutation"].x = torch.as_tensor(co.mutation_feat, dtype=torch.float)
    data["cds"].channel = torch.tensor(
        [CHANNEL_IX.get(co.cds_channel.get(c, "unknown"), CHANNEL_IX["unknown"])
         for c in co.cds],
        dtype=torch.long,
    )

    y = torch.full((len(co.samples), len(co.drugs)), MISSING, dtype=torch.long)
    for (smp, drug), sir in co.labels.items():
        if smp in s_ix and drug in d_ix:
            y[s_ix[smp], d_ix[drug]] = SIR_TO_ORDINAL[sir]
    data["sample"].y = y

    stds = sorted({v for v in co.breakpoint_std.values()}) or ["default"]
    std_ix = _index(stds)
    bp = torch.zeros(len(co.samples), len(co.drugs), dtype=torch.long)
    for (smp, drug), std in co.breakpoint_std.items():
        if smp in s_ix and drug in d_ix:
            bp[s_ix[smp], d_ix[drug]] = std_ix[std]
    data["sample"].breakpoint_std = bp
    data.breakpoint_standards = stds

    clades = sorted(set(co.clade.values()))
    cl_ix = _index(clades)
    data["sample"].clade = torch.tensor(
        [cl_ix.get(co.clade.get(s, clades[0]), 0) for s in co.samples],
        dtype=torch.long,
    )

    data["gene_family", "contains", "cds"].edge_index = _edge_index(
        [(f, c) for c, f in co.cds_family], f_ix, c_ix)
    if FAMILY_MODE == "updown":
        # Cùng tập cạnh, đảo chiều. Không phải cạnh mới: cùng một sự kiện
        # "allele c thuộc họ f", đọc theo chiều kia.
        data["cds", "in_family", "gene_family"].edge_index = _edge_index(
            [(c, f) for c, f in co.cds_family], c_ix, f_ix)
    if USE_MUTATION_NODES:
        data["mutation", "on", "cds"].edge_index = _edge_index(
            [(m, c) for c, m in co.cds_mutation], m_ix, c_ix)
        data["gene_family", "anchors", "mutation"].edge_index = _edge_index(
            [(f, m) for m, f in co.mutation_family], f_ix, m_ix)

    data["cds", "co_occurs", "cds"].edge_index = torch.zeros(2, 0, dtype=torch.long)
    data["cds", "co_occurs", "cds"].edge_weight = torch.zeros(0)

    per_channel: dict[str, list[tuple[int, int, float]]] = {c: [] for c in CHANNELS}
    for smp, cds, copy in co.sample_cds:
        if smp not in s_ix or cds not in c_ix:
            continue
        ch = co.cds_channel.get(cds, "unknown")
        if ch not in CHANNEL_IX:
            ch = "unknown"
        per_channel[ch].append((c_ix[cds], s_ix[smp], float(copy)))

    for ch in CHANNELS:
        rel = ("cds", f"evidence_{ch}", "sample")
        rows = per_channel[ch]
        if rows:
            src, dst, copy = zip(*rows)
            data[rel].edge_index = torch.tensor([src, dst], dtype=torch.long)
            data[rel].edge_attr = torch.tensor(copy, dtype=torch.float).unsqueeze(-1)
        else:
            data[rel].edge_index = torch.zeros(2, 0, dtype=torch.long)
            data[rel].edge_attr = torch.zeros(0, 1)

    data.drugs = list(co.drugs)
    data.channels = list(CHANNELS)
    data.cds_ids = list(co.cds)
    return data

def evidence_relations() -> list[tuple[str, str, str]]:
    return [("cds", f"evidence_{c}", "sample") for c in CHANNELS]

# MẶC ĐỊNH: ĐỒ THỊ KHÔNG CÓ TẦNG NÚT MUTATION.
# Đồ thị pan-genome gồm sample, cds, gene_family và các nút giả (POINT::,
# ::absent) — nút giả mang kiểu 'cds' để dùng lại nguyên bộ máy kênh/top-k/L1.
# Cờ dưới đây do to_hetero_data() đặt lại theo dữ liệu thực, nên mô hình,
# preflight và chẩn đoán luôn nhìn thấy cùng một tập quan hệ.
USE_MUTATION_NODES = False

# ── ĐƯỜNG HAI CHIỀU QUA HỌ GENE ──────────────────────────────────────────
# "down"   chỉ gene_family -> cds. Mỗi cds có ĐÚNG MỘT họ, nên softmax của
#          GATv2 chạy trên một phần tử và bằng 1: attention là phép đồng
#          nhất, và nút họ gen không bao giờ được cập nhật vì không quan hệ
#          nào đổ vào nó. 53% nút cds thậm chí không có họ, nên chúng không
#          nhận thông điệp nào cả.
# "updown" thêm cds -> gene_family. Nút họ gen được tổng hợp TỪ các allele
#          thành viên, rồi lớp sau đẩy ngược xuống: đường hai bước
#          allele -> họ -> allele, để các allele của cùng một gene chia sẻ
#          sức mạnh thống kê.
#
# Vì sao là quan hệ này chứ không phải cds<->cds đồng xuất hiện hay
# sample->cds: trong quần thể dòng vô tính, ĐỒNG XUẤT HIỆN CHÍNH LÀ DÒNG
# PHÁT SINH. Hai lựa chọn kia bơm vào đúng thứ tín hiệu mà bài đang tìm
# cách loại, và sẽ làm tăng độ chính xác theo cách không đọc được. Quan hệ
# họ gene thì không: nó nhóm allele theo tương đồng trình tự, một tính chất
# của gene chứ không của quần thể.
FAMILY_MODE = _A.family_mode

def encoder_relations() -> list[tuple[str, str, str]]:
    rels = [
        ("gene_family", "contains", "cds"),
        ("cds", "co_occurs", "cds"),
    ]
    if FAMILY_MODE == "updown":
        rels.insert(0, ("cds", "in_family", "gene_family"))
    if USE_MUTATION_NODES:
        rels.insert(0, ("mutation", "on", "cds"))
    return rels

# ── XUẤT BẢNG RA CSV ─────────────────────────────────────────────────────
# Mọi bảng đi vào bài báo đều đi qua đây. Lý do: bảng in ra màn hình bị cắt,
# bị cuộn mất, và khi viết bài thì phải gõ tay lại — đó là chỗ con số sai.
#
# TÊN FILE KÈM RUN_TAG. Hai nhánh của D1 (pooled / allele) chạy CÙNG một
# notebook và sinh CÙNG một bộ bảng; không gắn thẻ thì nhánh chạy sau ghi đè
# nhánh chạy trước và phép so biến mất mà không ai biết.
import csv as _csv
import os as _os

CSV_DIR = _A.results_dir
_os.makedirs(CSV_DIR, exist_ok=True)
CSV_WRITTEN = []

def run_tag():
    """Thẻ cấu hình, suy từ biến toàn cục đang có — KHÔNG gõ tay.

    Cell 4g dùng đúng hàm này để đặt RUN_TAG, nên tên file CSV và tên file
    seeds_*.json luôn khớp nhau. Hai chỗ đặt tên theo hai công thức là cách
    chắc chắn nhất để về sau không ghép được bảng với lần chạy sinh ra nó.
    """
    g = globals()
    t = str(g.get("MUTATION_MODE", "mut"))
    if g.get("POINT_POOLING", "pooled") != "pooled":
        t += "_" + str(g["POINT_POOLING"])
    if g.get("CHANNEL_MODE", "mechanism") != "mechanism":
        t += "_1ch"
    if g.get("FAMILY_MODE", "down") != "down":
        t += "_fam" + str(g["FAMILY_MODE"])
    # v2: công tắc bộ lọc 4c2 và nút ::absent. Giá trị mặc định KHÔNG thêm gì
    # vào thẻ, nên thẻ của nhánh mặc định vẫn là 'none' — vì vậy lần chạy v2
    # phải ghi vào thư mục KHÁC lần chạy cũ (make_runs_v2 lo việc đó), và cấu
    # hình ghi kèm có thêm các khoá này để phép so ghép cặp phân biệt được.
    if g.get("ABSENT_CARRIERS", "raw") != "raw":
        t += "_abs" + str(g["ABSENT_CARRIERS"])
    if g.get("CORE_FAMILY_FILTER", True) is False:
        t += "_nocore"
    if g.get("CORE_RESCUE"):
        t += "_rescue"
    if g.get("REQUIRE_FAMILY"):
        t += "_famonly"
    if g.get("DROP_BACKGROUND"):
        t += "_drop"
    if g.get("TOPK") not in (None, 64):
        t += f"_k{g['TOPK']}"
    return t

def emit_csv(name, rows, tagged=True):
    """rows = list[dict]. -> đường dẫn file đã ghi, hoặc None nếu rỗng.

    tagged=True thì tên file kèm RUN_TAG (bảng phụ thuộc cấu hình đang chạy).
    tagged=False cho bảng KHÔNG đổi giữa các nhánh — cohort, phép chia, đường
    cơ sở. Ghi chúng một lần, không nhân bản theo nhánh.
    """
    rows = [r for r in rows if r]
    if not rows:
        print(f"  (csv) {name}: không có dòng nào — bỏ qua")
        return None
    fn = _os.path.join(CSV_DIR, f"{name}_{run_tag()}.csv" if tagged
                       else f"{name}.csv")
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(fn, "w", newline="", encoding="utf-8-sig") as f:
        w = _csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    if fn not in CSV_WRITTEN:
        CSV_WRITTEN.append(fn)
    print(f"  (csv) {fn}  —  {len(rows)} dòng × {len(cols)} cột")
    return fn

def _r4(x):
    """Làm tròn 4 chữ số và biến NaN thành ô rỗng, để CSV mở bằng Excel không
    ra chuỗi 'nan' rồi bị đọc thành text."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    return "" if x != x else round(x, 4)

# ----------------------------------------------------------------------
# Cell 2 — MÔ HÌNH  (giữ nguyên như bản gốc)
def grouped_topk_mask(score: torch.Tensor, index: torch.Tensor, num_groups: int, k: int) -> torch.Tensor:
    E = score.numel()
    if E == 0 or k <= 0:
        return torch.ones(E, dtype=torch.bool, device=score.device)
    order = torch.argsort(score, descending=True)
    g = index[order]
    perm = torch.argsort(g, stable=True)
    g_sorted = g[perm]
    counts = torch.bincount(g_sorted, minlength=num_groups)
    offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    ranks = torch.arange(E, device=score.device) - offsets[g_sorted]
    keep_sorted = ranks < k
    keep_in_order = torch.empty(E, dtype=torch.bool, device=score.device)
    keep_in_order[perm] = keep_sorted
    keep = torch.empty(E, dtype=torch.bool, device=score.device)
    keep[order] = keep_in_order
    return keep

class ElementEncoder(nn.Module):
    def __init__(self, in_dims: dict[str, int], hidden: int = 64, heads: int = 4, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        assert hidden % heads == 0, (
            f"hidden={hidden} phải chia hết cho heads={heads}; nếu không, đầu ra "
            f"GATv2 là (hidden//heads)*heads != hidden và residual sẽ lệch shape")
        self.dropout = dropout
        self.lift = nn.ModuleDict({nt: nn.Linear(d, hidden) for nt, d in in_dims.items()})
        self.convs = nn.ModuleList()
        for _ in range(layers):
            self.convs.append(HeteroConv({
                rel: GATv2Conv((hidden, hidden), hidden // heads, heads=heads, add_self_loops=False, dropout=dropout)
                for rel in encoder_relations()
            }, aggr="sum"))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, data) -> torch.Tensor:
        x = {nt: self.lift[nt](data[nt].x) for nt in self.lift}
        ei = {rel: data[rel].edge_index for rel in encoder_relations()}
        for conv in self.convs:
            out = conv(x, ei)
            x = {nt: (F.elu(out[nt]) + x[nt] if nt in out else x[nt]) for nt in x}
            x = {nt: F.dropout(v, self.dropout, self.training) for nt, v in x.items()}
        return F.normalize(self.norm(x["cds"]), dim=-1)

class ChannelEvidence(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add", node_dim=0)

    def forward(self, x_cds, u, edge_index, copy_number, num_samples, topk=None):
        ev = F.softplus(x_cds[edge_index[0]] @ u.t())
        ev = ev * torch.log2(1.0 + copy_number)
        mask = None
        if topk is not None and ev.numel() > 0:
            mask = grouped_topk_mask(ev.sum(-1).detach(), edge_index[1], num_samples, topk)
            ev = ev * mask.unsqueeze(-1)
        a = torch.zeros(num_samples, ev.size(-1), device=ev.device, dtype=ev.dtype)
        if ev.numel() > 0:
            a.index_add_(0, edge_index[1], ev)
        return a, ev, mask

class ChannelReadout(nn.Module):
    def __init__(self, hidden: int, n_drugs: int, rank: int = 16, topk_per_channel: int | None = 5):
        super().__init__()
        self.channels = list(CHANNELS)
        self.topk = topk_per_channel
        self.drug_emb = nn.Parameter(torch.randn(n_drugs, rank) * 0.1)
        self.W = nn.Parameter(torch.randn(len(CHANNELS), rank, hidden) * 0.1)
        self.log_gamma = nn.Parameter(torch.zeros(len(CHANNELS)))
        self.prop = ChannelEvidence()

    def channel_u(self) -> torch.Tensor:
        return torch.einsum("dr,crh->cdh", self.drug_emb, self.W)

    def forward(self, x_cds, data):
        n_s = data["sample"].num_nodes
        u = self.channel_u()
        gamma = F.softplus(self.log_gamma)
        per_channel, detail = [], {}
        for ci, rel in enumerate(evidence_relations()):
            a, ev, mask = self.prop(x_cds, u[ci], data[rel].edge_index, data[rel].edge_attr, n_s, self.topk)
            per_channel.append(gamma[ci] * torch.log1p(a))
            detail[self.channels[ci]] = (data[rel].edge_index, ev, mask)
        contrib = torch.stack(per_channel, dim=1)
        return contrib.sum(1), contrib, detail

class OrdinalHead(nn.Module):
    """`binary=True` khi dữ liệu chỉ có S/R, không có hạng I.

    Với hai ngưỡng nhưng không có nhãn I, hai lực kéo NGƯỢC CHIỀU nhau: mẫu S
    đẩy θ_I lên, mẫu R đẩy θ_R xuống, trong khi ràng buộc θ_R = θ_I + softplus(δ)
    lại bắt θ_R ≥ θ_I. Tối ưu chỉ có thể ép softplus(δ) → 0, tức tự tìm về một
    ngưỡng duy nhất — nhưng phải tốn gradient để tới đó. Khai báo thẳng thì gọn
    hơn và bỏ được một tham số mỗi thuốc.
    """

    def __init__(self, n_drugs: int, n_standards: int = 1, scale_init: float = 1.0,
                 binary: bool = False):
        super().__init__()
        self.binary = binary
        self.theta_I = nn.Parameter(torch.zeros(n_standards, n_drugs) + 1.0)
        self.delta = nn.Parameter(torch.zeros(n_standards, n_drugs))
        self.log_scale = nn.Parameter(torch.tensor(float(scale_init)).log())

    def thresholds(self):
        tI = self.theta_I
        if self.binary:
            return tI, tI + 1e-6          # P(I) ≈ 0, còn đúng một ranh giới
        return tI, tI + F.softplus(self.delta) + 1e-3

    def forward(self, z, std_ix=None):
        tI, tR = self.thresholds()
        if std_ix is None:
            tI, tR = tI[0].unsqueeze(0), tR[0].unsqueeze(0)
        else:
            tI, tR = tI[std_ix], tR[std_ix]
        s = F.softplus(self.log_scale)
        return s * (z - tI), s * (z - tR)

class AmrChannelGNN(nn.Module):
    def __init__(self, in_dims, n_drugs, n_standards=1, hidden=64, heads=4, layers=2, rank=16, topk_per_channel=5, dropout=0.3, interaction_rank=0, max_pairs=32, binary=False):
        super().__init__()
        self.encoder = ElementEncoder(in_dims, hidden, heads, layers, dropout)
        self.readout = ChannelReadout(hidden, n_drugs, rank, topk_per_channel)
        self.head = OrdinalHead(n_drugs, n_standards, binary=binary)
        self.interaction_rank = interaction_rank
        self.max_pairs = max_pairs
        if interaction_rank > 0:
            self.P = nn.Linear(hidden, interaction_rank, bias=False)

    def forward(self, data, use_std=True):
        v = self.encoder(data)
        z, contrib, detail = self.readout(v, data)
        if self.interaction_rank > 0:
            z = z + self._interaction(v, data, detail)
        std = data["sample"].breakpoint_std if use_std else None
        if std is not None and self.head.theta_I.size(0) == 1:
            std = None
        lo_I, lo_R = self.head(z, std)
        return {"z": z, "logit_I": lo_I, "logit_R": lo_R, "contrib": contrib, "detail": detail, "v_cds": v}

    def _interaction(self, v, data, detail):
        n_s = data["sample"].num_nodes
        p = self.P(v)
        acc = torch.zeros(n_s, p.size(-1), device=v.device)
        sq = torch.zeros(n_s, p.size(-1), device=v.device)
        for ei, ev, mask in detail.values():
            if ei.numel() == 0:
                continue
            keep = mask if mask is not None else torch.ones(ei.size(1), dtype=torch.bool, device=v.device)
            src, dst = ei[0][keep], ei[1][keep]
            pj = p[src]
            acc.index_add_(0, dst, pj)
            sq.index_add_(0, dst, pj * pj)
        inter = 0.5 * (acc.pow(2).sum(-1) - sq.sum(-1))
        return inter.unsqueeze(-1)

# ----------------------------------------------------------------------
# Cell 3 — MẤT MÁT, TRỌNG SỐ LỚP, VÒNG HUẤN LUYỆN   (đã sửa lỗi 9, 10)
EPS = 1e-7

def ordinal_nll(logit_I, logit_R, y, class_weight=None):
    """NLL thứ bậc S < I < R, bỏ qua ô thiếu nhãn (y = -1)."""
    obs = y != MISSING
    if obs.sum() == 0:
        return logit_I.sum() * 0.0
    p_ge_I = torch.sigmoid(logit_I).clamp(EPS, 1 - EPS)
    p_ge_R = torch.sigmoid(logit_R).clamp(EPS, 1 - EPS)
    p_ge_R = torch.minimum(p_ge_R, p_ge_I - EPS).clamp(EPS, 1 - EPS)
    p = torch.stack([1 - p_ge_I, p_ge_I - p_ge_R, p_ge_R], dim=-1).clamp_min(EPS)
    nll = -p.log().gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    if class_weight is not None:
        nll = nll * class_weight.gather(1, y.clamp_min(0).t()).t()
    return (nll * obs).sum() / obs.sum()


def sparsity_penalty(out, l1: float = 1e-3):
    """SỬA 10: chuẩn hoá theo số ô THỰC SỰ ĐƯỢC GIỮ, không phải toàn bộ ô.

    Bản cũ chia cho cả những ô đã bị top-k zero hoá, nên cường độ L1 thực tế
    phụ thuộc vào k: đổi k từ 5 sang 2 là âm thầm siết L1 lên hơn hai lần.
    """
    total, n = 0.0, 0
    for _, ev, mask in out["detail"].values():
        if ev.numel() == 0:
            continue
        total = total + ev.abs().sum()
        n += int(mask.sum()) * ev.size(-1) if mask is not None else ev.numel()
    return l1 * total / max(n, 1)


def class_weights(y, n_drugs, device=None, cap: float = 10.0):
    """Chỉ chuẩn hoá trên các hạng CÓ MẶT, và chặn trên.

    Bản cũ dùng clamp_min(1.0) rồi chia cho 3 hạng kể cả hạng vắng mặt. Một
    thuốc có 5 mẫu R trên 1.000 cho trọng số 66× — đủ để gradient nổ và mô hình
    dao động quanh lớp thiểu số thay vì học.

    LỖI THIẾT BỊ (chỉ nổ trên GPU, CPU chạy im): dòng `wd = torch.ones(3)` tạo
    tensor trên CPU, trong khi `present` và `cnt` nằm trên CUDA vì chúng dẫn
    xuất từ `y`. Phép `wd[present] = ...` khi đó trộn chỉ số CUDA vào tensor
    CPU và PyTorch báo lỗi. Fixture chạy CPU nên KHÔNG BAO GIỜ bắt được — mọi
    tensor tạo trong hàm này phải lấy device từ `y`, không được để mặc định.
    """
    dev = device if device is not None else y.device
    w = torch.ones(n_drugs, 3, device=dev)
    for d in range(n_drugs):
        col = y[:, d]
        col = col[col != MISSING]
        if col.numel() == 0:
            continue
        cnt = torch.bincount(col, minlength=3).float()
        present = cnt > 0
        wd = torch.ones(3, device=cnt.device)        # ← device, không để mặc định
        wd[present] = cnt[present].sum() / (present.sum() * cnt[present])
        w[d] = wd.clamp(1.0 / cap, cap).to(dev)
    return w


@torch.no_grad()
def predict(model, data):
    model.eval()
    o = model(data)
    pI = torch.sigmoid(o["logit_I"])
    pR = torch.sigmoid(o["logit_R"]).minimum(pI)
    probs = torch.stack([1 - pI, pI - pR, pR], -1)
    return probs.argmax(-1), probs, o


def _ranks(x):
    """Hạng trung bình, xử lý đồng hạng (average ranks). Cần thiết vì mô hình
    này sinh RẤT NHIỀU điểm bằng nhau: một mẫu không mang phần tử kháng nào
    thì z = 0 đúng bằng nhau. Nếu phá đồng hạng tuỳ tiện thì AUC-ROC bị thổi
    phồng hoặc dìm xuống tuỳ thứ tự sắp xếp."""
    n = x.numel()
    o = torch.argsort(x)
    xs = x[o]
    r = torch.empty(n, dtype=torch.double, device=x.device)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def auc_roc(y_true, score):
    """AUC-ROC qua thống kê Mann-Whitney U, có xử lý đồng hạng.

    AUC = (sum(hạng của lớp dương) - nP(nP+1)/2) / (nP·nN)
    Không cần sklearn, và bằng đúng sklearn.metrics.roc_auc_score.
    """
    t = y_true.reshape(-1).float()
    nP, nN = float(t.sum()), float((1 - t).sum())
    if nP == 0 or nN == 0:
        return float("nan")
    r = _ranks(score.reshape(-1).double())
    return float((r[t > 0].sum() - nP * (nP + 1) / 2) / (nP * nN))


def auc_pr(y_true, score):
    """AUC-PR (average precision), có xử lý đồng hạng.

    Bản trước sắp giảm dần rồi cộng dồn, tức là ngầm giả định không có điểm
    nào bằng nhau — với mô hình này thì sai. Bản này gộp các điểm bằng nhau
    thành MỘT ngưỡng, đúng như sklearn.metrics.average_precision_score.
    """
    t = y_true.reshape(-1).float()
    npos = float(t.sum())
    if npos == 0:
        return float("nan")
    o = torch.argsort(score.reshape(-1), descending=True)
    ts, ss = t[o], score.reshape(-1)[o]
    tp = torch.cumsum(ts, 0)
    n = torch.arange(1, ts.numel() + 1, device=ts.device, dtype=ts.dtype)
    # chỉ lấy điểm cuối của mỗi nhóm đồng hạng
    last = torch.ones_like(ss, dtype=torch.bool)
    last[:-1] = ss[:-1] != ss[1:]
    prec, rec = (tp / n)[last], (tp / npos)[last]
    rec_prev = torch.cat([rec.new_zeros(1), rec[:-1]])
    return float(((rec - rec_prev) * prec).sum())


# giữ tên cũ cho tương thích
average_precision = auc_pr


def score(model, data, mask, drugs, tag=""):
    """CHỈ SỐ CHÍNH LÀ BALANCED ACCURACY, không phải accuracy.

    Lý do, lấy thẳng từ lần chạy thật của anh trên tập test:

        thuốc   acc     acc − đa số      bal-acc
        GEN    0.903      +0.000          0.919
        CTZ    0.897      −0.006          0.887
        TZP    0.709      −0.230          0.705

    Cả ba thuốc này bị "lift = acc − đa số" chấm là vô dụng hoặc tệ hơn đoán
    bừa, trong khi balanced accuracy cho thấy chúng học rất tốt. Nguyên nhân:
    hàm mất mát có TRỌNG SỐ LỚP nên nó tối ưu sai số cân bằng, còn accuracy lại
    thưởng cho việc đoán lớp đa số. Hai thứ kéo ngược nhau, và với TZP (94% là
    S) thì mô hình đúng khi đánh đổi accuracy lấy độ nhạy.

    Bảng dưới in cả bốn: acc để đối chiếu, sens/spec để thấy đánh đổi, bal-acc
    và AUPRC làm chỉ số quyết định.
    """
    y = data["sample"].y
    pred, probs, _ = predict(model, data)
    rows, bals = [], []
    for d, name in enumerate(drugs):
        m = mask & (y[:, d] != MISSING)
        if int(m.sum()) < 5:
            continue
        yt, yp = y[m, d], pred[m, d]
        c = torch.bincount(yt, minlength=3).float()
        acc = float((yp == yt).float().mean())
        maj = float(c.max() / c.sum())
        isR = yt == 2
        nR, nS = float(isR.sum()), float((~isR).sum())
        sens = float(((yp == 2) & isR).sum()) / max(nR, 1)
        spec = float(((yp != 2) & ~isR).sum()) / max(nS, 1)
        bal = (sens + spec) / 2
        # bal-acc BA HẠNG, chỉ có nghĩa khi thật sự quan sát được hạng I.
        # Cột `acc` đếm khớp đúng 3 hạng, còn sens/spec/bal/AUC đều là R-vs-
        # không-R. Khi có nhãn I hai thứ đó đo hai bài toán khác nhau: CET ra
        # acc 0.723 nhưng bal-acc 0.924 chỉ vì mô hình nhầm S↔I. Không tách ra
        # thì bảng tự mâu thuẫn.
        bal3 = float(np.mean([
            float((yp[yt == k] == k).float().mean()) for k in range(3)
            if int((yt == k).sum()) > 0]))
        sc = probs[m, d, 2]
        ap, roc = auc_pr(isR, sc), auc_roc(isR, sc)
        prev = float(isR.float().mean())      # AUC-PR ngẫu nhiên = tỉ lệ dương
        bals.append(bal)
        rows.append((name, int(m.sum()), acc, maj, sens, spec, bal, roc, ap,
                     prev, int(torch.unique(yp).numel()), bal3,
                     int((yt == 1).sum())))
    if tag:
        print(f"\n  {tag}")
        has_I = any(r[12] > 0 for r in rows)
        print(f"  {'thuốc':<8}{'n':>6}{'acc':>7}{'đa số':>7}{'sens':>7}{'spec':>7}"
              f"{'BAL-ACC':>9}{'AUC-ROC':>9}{'AUC-PR':>8}{'PR ngẫu':>9}{'lift':>7}"
              + (f"{'nI':>5}{'bal3':>7}" if has_I else ""))
        for r in rows:
            flag = "  ← hằng số" if r[10] == 1 else ""
            lift = r[8] / r[9] if r[9] > 0 else float("nan")
            print(f"  {r[0]:<8}{r[1]:>6}{r[2]:>7.3f}{r[3]:>7.3f}{r[4]:>7.3f}"
                  f"{r[5]:>7.3f}{r[6]:>9.3f}{r[7]:>9.3f}{r[8]:>8.3f}"
                  f"{r[9]:>9.3f}{lift:>7.1f}"
                  + (f"{r[12]:>5}{r[11]:>7.3f}" if has_I else "") + flag)
        if rows:
            print(f"  {'TRUNG BÌNH':<8}{'':>6}{'':>7}{'':>7}{'':>7}{'':>7}"
                  f"{sum(bals)/len(bals):>9.3f}"
                  f"{np.nanmean([r[7] for r in rows]):>9.3f}"
                  f"{np.nanmean([r[8] for r in rows]):>8.3f}")
        if has_I:
            print("  (nI = số mẫu hạng I. 'BAL-ACC' và mọi cột trước nó là"
                  " R-vs-KHÔNG-R;")
            print("   'bal3' mới là balanced accuracy BA HẠNG, và 'acc' cũng là"
                  " 3 hạng.")
        print("  ('PR ngẫu' = tỉ lệ mẫu R, tức AUC-PR của bộ đoán ngẫu nhiên.")
        print("   'lift' = AUC-PR / PR ngẫu. AUC-ROC gần 1 mà lift thấp nghĩa là")
        print("   mô hình xếp hạng tốt nhưng vẫn sai nhiều ở nhóm hiếm.)")
    # trả cả bảng theo thuốc để cell 4h so với đường cơ sở ST
    score.per_drug = {r[0]: r[6] for r in rows}
    score.auc = {r[0]: (r[7], r[8]) for r in rows}
    # LƯU DỰ ĐOÁN THÔ. Không có cái này thì mọi khoảng tin cậy trong bài đều
    # là phương sai theo SEED — tức nhiễu khởi tạo — chứ không phải bất định
    # do LẤY MẪU TẬP TEST. Hai thứ khác nhau, và với n_test 112–331 thì cái
    # thứ hai lớn hơn nhiều. Cell 4f4 bootstrap trên chính các vector này.
    score.idx = mask.cpu().numpy().nonzero()[0]
    score.y_true = y[mask].cpu().numpy()
    score.y_pred = pred[mask].cpu().numpy()
    score.p_R = probs[mask, :, 2].cpu().numpy()
    return (sum(bals) / len(bals)) if bals else 0.5


def train_model(model, data, train_mask, val_mask, drugs=None,
                epochs=_A.epochs, lr=5e-3, weight_decay=1e-4, l1=1e-3, patience=120,
                log_every=25):
    """SỬA 4: mặc định 600 epoch / lr 5e-3 / patience 120.

    Đo trên cohort tổng hợp 700 mẫu × 811 phần tử, độ nâng so với lớp đa số đi
    +0.04 (ep 40) → +0.12 (100) → +0.26 (200) → +0.31 (400), val NLL giảm ĐƠN
    ĐIỆU gần 500 epoch. Dừng ở 150 epoch cho ra đúng triệu chứng "không học
    được gì" mặc dù không có gì hỏng.

    Cột `z σ` trong log là cột quan trọng nhất: độ lệch chuẩn của điểm tiềm ẩn
    giữa các mẫu. Gần 0 ⇒ mọi mẫu cùng một điểm ⇒ đang dự đoán tiên nghiệm.
    Còn TĂNG ⇒ còn đang học, đừng dừng.
    """
    y = data["sample"].y
    # SỬA RÒ RỈ (phản biện 2: "filters may have been built on all isolates").
    # Bản cũ truyền `y` ĐẦY ĐỦ, nên tần suất lớp của val và test đi vào hàm
    # mất mát. Đây không phải rò rỉ nhãn từng mẫu, nhưng vẫn là một đại lượng
    # được khớp trên dữ liệu held-out — và nó làm cho câu bài báo cần nói được
    # ("no phenotype label outside the training split enters any fitted
    # quantity") trở thành SAI. Một dòng này là điều kiện để viết câu đó.
    cw = class_weights(y[train_mask], y.size(1), device=y.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, hist = float("inf"), None, 0, []

    print(f"  {'ep':>5}{'nll':>9}{'l1':>8}{'val':>9}{'z σ':>8}"
          f"{'ev chết':>9}{'kênh':>6}{'bal(val)':>10}")
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        out = model(data)
        nll = ordinal_nll(out["logit_I"][train_mask], out["logit_R"][train_mask],
                          y[train_mask], cw)
        pen = sparsity_penalty(out, l1)
        (nll + pen).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            o = model(data)
            vl = ordinal_nll(o["logit_I"][val_mask], o["logit_R"][val_mask],
                             y[val_mask], cw).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"  dừng sớm ở epoch {ep} (val không cải thiện {patience} epoch)")
                break

        if ep % log_every == 0 or ep == epochs - 1:
            with torch.no_grad():
                # SỬA: chỉ tính trên ô top-k GIỮ LẠI. Bản cũ tính cả ô đã bị
                # mask zero hoá nên luôn báo "100% chết" khi k nhỏ so với bậc
                # mẫu — vô nghĩa và gây hiểu nhầm là evidence đã chết.
                kept = [e[mk] if mk is not None else e.reshape(-1)
                        for _, e, mk in o["detail"].values() if e.numel()]
                ev = (torch.cat([k.reshape(-1) for k in kept]) if kept
                      else torch.zeros(1, device=y.device))
                dead = float((ev < 1e-3).float().mean())
                zs = float(o["z"].std())
                nch = int((o["contrib"].mean((0, 2)) > 1e-3).sum())
            lf = score(model, data, val_mask, drugs) if drugs else float("nan")
            hist.append((ep, zs, vl))
            print(f"  {ep:>5}{nll.item():>9.4f}{pen.item():>8.4f}{vl:>9.4f}{zs:>8.3f}"
                  f"{dead:>9.0%}{nch:>6}{lf:>10.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # ── CÔNG SỨC HUẤN LUYỆN, GHI LẠI ĐỂ SO GIỮA HAI NHÁNH ────────────────
    # Khi so hai biểu diễn, rủi ro lớn nhất KHÔNG phải là biểu diễn nào tốt
    # hơn mà là một nhánh được huấn luyện kỹ hơn nhánh kia. Nhánh 'allele' có
    # nhiều nút bằng chứng hơn hẳn, nên encoder phải học ánh xạ nhiều vector
    # đặc trưng riêng biệt hơn — nếu nó dừng sớm hơn thì "phân mảnh làm hỏng"
    # trở thành không bác bỏ được: chênh lệch nào cũng đổ cho thiếu huấn luyện.
    # Cell 4g2 đọc hai con số này và từ chối kết luận nếu chúng lệch nhau.
    train_model.stop_epoch = ep
    train_model.hit_cap = (ep >= epochs - 1)
    train_model.still_moving = False

    # Chẩn đoán tự động từ lịch sử
    if len(hist) >= 4:
        half = len(hist) // 2
        d_val = hist[half][2] - hist[-1][2]
        d_z = hist[-1][1] - hist[half][1]
        train_model.still_moving = bool(d_val > 0.01)
        if hist[-1][1] < 1e-2:
            print("\n  ✗ z gần như hằng số — mô hình đang dự đoán tiên nghiệm.")
        elif d_val > 0.01 or d_z > 0.05:
            # Hai nguyên nhân KHÁC HẲN nhau, trước đây gộp làm một dòng:
            #   d_val > 0.01  -> val CÒN GIẢM THẬT, thiếu huấn luyện thật
            #   d_z   > 0.05  -> chỉ có z σ còn nở ra. Thang đo tiếp tục phình
            #                    sau khi val đã phẳng là bình thường và early
            #                    stopping đã khôi phục best_state — KHÔNG phải
            #                    thiếu huấn luyện. Cảnh báo gộp làm người chạy
            #                    tưởng mọi seed đều hỏng.
            if d_val > 0.01:
                print(f"\n  ! THIẾU HUẤN LUYỆN: val còn giảm {d_val:+.3f} ở "
                      f"cuối. Tăng `epochs`/`patience` rồi chạy lại.")
            else:
                print(f"\n  (z σ còn nở {d_z:+.3f} nhưng val đã phẳng "
                      f"[{d_val:+.3f}] — thang đo phình sau hội tụ, bình "
                      f"thường; best_state đã khôi phục.)")
    return best

# ----------------------------------------------------------------------
# Cell 3b — PREFLIGHT (mới). Dừng sớm và nói rõ chỗ hỏng, thay vì để anh huấn
#           luyện 150 epoch rồi mới biết. Chạy vài giây.
import collections

def preflight(data, drugs, raw_sample_cds=None, cds_ids=None, sample_ids=None,
              raw_graph_edges=None):
    print("=" * 72); print("PREFLIGHT"); print("=" * 72)
    fail, warn, no_I = [], [], []

    # [1] cạnh bằng chứng theo kênh
    print("\n[1] Cạnh bằng chứng theo kênh")
    per = {}
    for c in CHANNELS:
        per[c] = data["cds", f"evidence_{c}", "sample"].edge_index.size(1)
        print(f"    {c:<14}{per[c]:>12,}")
    tot = sum(per.values())
    print(f"    {'TỔNG':<14}{tot:>12,}")
    if tot == 0:
        fail.append("KHÔNG CÓ CẠNH BẰNG CHỨNG NÀO. Nút sample không nhận được gì, "
                    "mọi mẫu có z=0, mô hình chỉ chỉnh được ngưỡng — đúng hình dạng "
                    "của loss 0.616→0.576. Kiểm tra hàm kind() ở cell phân rã đồ thị.")
    elif per["unknown"] / tot > 0.8:
        warn.append(f"{per['unknown']/tot:.0%} cạnh ở kênh 'unknown' — cấu trúc kênh "
                    f"gần như trơ. Cell gán kênh sẽ tự nâng topk để bù.")

    # [2] mẫu bị cô lập
    n_s = data["sample"].num_nodes
    indeg = torch.zeros(n_s)
    for c in CHANNELS:
        ei = data["cds", f"evidence_{c}", "sample"].edge_index
        if ei.numel():
            if int(ei[1].max()) >= n_s or int(ei[0].max()) >= data["cds"].num_nodes:
                fail.append(f"evidence_{c}: chỉ số cạnh vượt biên — nhiều khả năng "
                            f"đã đảo chiều (phải là cds → sample).")
                continue
            indeg.index_add_(0, ei[1].cpu(), torch.ones(ei.size(1)))
    dead = int((indeg == 0).sum())
    print(f"\n[2] Mẫu không có cạnh bằng chứng: {dead}/{n_s} ({dead/max(n_s,1):.0%})")
    if tot:
        print(f"    bậc mẫu: trung vị {int(indeg.median())}, tối đa {int(indeg.max())}")
    if dead > 0.2 * n_s:
        fail.append(f"{dead}/{n_s} mẫu bị cô lập — chúng luôn nhận z=0.")
    elif dead:
        warn.append(f"{dead}/{n_s} mẫu không có cạnh bằng chứng nào — chúng luôn "
                    f"nhận z=0 và chỉ đoán được theo ngưỡng.")

    # [3] cạnh bị RƠI IM LẶNG trong to_hetero_data  (LỖI 6)
    if raw_sample_cds is not None:
        cset, sset = set(cds_ids), set(sample_ids)
        d_c = sum(1 for _, c, _ in raw_sample_cds if c not in cset)
        d_s = sum(1 for s, _, _ in raw_sample_cds if s not in sset)
        n_raw = max(len(raw_sample_cds), 1)
        print(f"\n[3] sample→cds thô: {len(raw_sample_cds):,}")
        print(f"    rơi vì cds KHÔNG có vector đặc trưng : {d_c:>10,} ({d_c/n_raw:.0%})")
        print(f"    rơi vì sample không có trong metadata: {d_s:>10,} ({d_s/n_raw:.0%})")
        if d_c > 0.2 * n_raw:
            fail.append(f"{d_c/n_raw:.0%} cạnh sample→cds bị bỏ IM LẶNG vì cds không "
                        f"nằm trong node_vecs — file '_filtered_' đã lọc bớt. "
                        f"Dùng file vector chưa lọc, hoặc lọc cds theo cùng danh sách.")
    if raw_graph_edges:
        print(f"    (đồ thị gốc {raw_graph_edges:,} cạnh)")

    # [4] nhãn
    y = data["sample"].y
    print("\n[4] Nhãn")
    for d, name in enumerate(drugs):
        col = y[:, d][y[:, d] != MISSING]
        cnt = torch.bincount(col, minlength=3).tolist() if col.numel() else [0, 0, 0]
        n = sum(cnt)
        print(f"    {name:<8}{n:>6} mẫu   S/I/R = {str(cnt):<20}"
              f"đa số {max(cnt)/max(n,1):.3f}")
        if n and sum(c > 0 for c in cnt) < 2:
            fail.append(f"{name}: chỉ còn một hạng — bỏ thuốc này ra.")
        elif n and cnt[1] == 0:
            no_I.append(name)
        elif n and min(c for c in cnt if c > 0) < 20:
            warn.append(f"{name}: hạng hiếm nhất chỉ {min(c for c in cnt if c>0)} mẫu.")

    if no_I and len(no_I) == len(drugs):
        warn.append(f"KHÔNG thuốc nào có hạng I ({len(no_I)}/{len(drugs)}). Dữ liệu "
                    f"là nhị phân S/R. Cell 4g sẽ tự chuyển sang đầu ra MỘT ngưỡng "
                    f"— hai ngưỡng θ_I < θ_R là thừa và còn kéo nhau ngược chiều.")
    elif no_I:
        warn.append(f"{len(no_I)}/{len(drugs)} thuốc không có hạng I: "
                    f"{', '.join(no_I[:6])}{'...' if len(no_I) > 6 else ''}")

    # [5] đặc trưng cds
    x = data["cds"].x
    uniq = int(torch.unique(x, dim=0).size(0))
    dupfrac = 1 - uniq / max(x.size(0), 1)
    print(f"\n[5] Đặc trưng cds {tuple(x.shape)}: duy nhất {uniq:,}/{x.size(0):,}  "
          f"|x|max {float(x.abs().max()):.2f}  cột hằng {int((x.std(0)<1e-6).sum())}")
    # Trùng đặc trưng chỉ CHẶN khi quá nửa; dưới ngưỡng đó nó chỉ là cảnh báo —
    # phần lớn cds trùng là cds hiếm, và cell lọc sẽ dọn chúng đi.
    if dupfrac > 0.5:
        fail.append(f"{dupfrac:.0%} phần tử có vector đặc trưng TRÙNG NHAU — "
                    f"encoder không phân biệt được chúng.")
    elif dupfrac > 0.02:
        warn.append(f"{x.size(0)-uniq:,} ({dupfrac:.0%}) phần tử trùng vector đặc "
                    f"trưng — chúng luôn nhận cùng bằng chứng. Phần lớn thường là "
                    f"cds hiếm; cell lọc (4c2) sẽ dọn bớt.")
    if float(x.abs().max()) > 50:
        warn.append("đặc trưng cds chưa chuẩn hoá — encoder dễ bão hoà.")
    if float(data["sample"].x.std()) > 1e-6:
        fail.append("nút sample có đặc trưng biến thiên — phải là vector hằng, "
                    "nếu không mô hình sẽ giấu dòng phát sinh vào đó.")

    # [6] quan hệ encoder
    print("\n[6] Quan hệ encoder")
    for rel in encoder_relations():
        print(f"    {'→'.join(rel):<42}{data[rel].edge_index.size(1):>12,}")
    if ("mutation", "on", "cds") not in data.edge_types:
        print("    (đồ thị không có tầng nút mutation — mặc định của mô hình)")
    mo = (data["mutation", "on", "cds"].edge_index
          if ("mutation", "on", "cds") in data.edge_types
          else torch.zeros(2, 0, dtype=torch.long))
    if mo.numel():
        deg = torch.bincount(mo[0].cpu(), minlength=data["mutation"].num_nodes)
        f1 = float((deg <= 1).float().mean())
        print(f"    nút mutation bậc ≤ 1: {f1:.0%}")
        if f1 > 0.8:
            warn.append(f"{f1:.0%} nút mutation có bậc ≤1 — tầng mutation không mang "
                        f"thông tin gì so với việc coi đột biến là đặc trưng của cds.")

    print("\n" + "=" * 72)
    for t, items in (("LỖI", fail), ("CẢNH BÁO", warn)):
        for i, m in enumerate(items, 1):
            print(f"  {'✗' if t=='LỖI' else '!'} {m}")
    if not fail and not warn:
        print("  Không thấy vấn đề cấu trúc.")
    print("=" * 72)
    return fail


@torch.no_grad()
def overfit_check(build_model, data, n=50, epochs=250):
    """Bài test nên chạy TRƯỚC mọi việc chỉnh siêu tham số: lấy 50 mẫu, tắt
    dropout và top-k, huấn luyện tới khi thuộc lòng. Mô hình lành mạnh PHẢI
    overfit được; nếu không thì lỗi ở dữ liệu hoặc kiến trúc, không phải lr."""
    with torch.enable_grad():
        y = data["sample"].y
        idx = (y != MISSING).any(1).nonzero(as_tuple=True)[0][:n]
        m = torch.zeros(y.size(0), dtype=torch.bool, device=y.device); m[idx] = True
        mod = build_model()
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Dropout):
                sub.p = 0.0
        mod.readout.topk = None
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-2, weight_decay=0.0)
        first = last = None
        for ep in range(epochs):
            mod.train(); opt.zero_grad()
            o = mod(data)
            loss = ordinal_nll(o["logit_I"][m], o["logit_R"][m], y[m])
            loss.backward(); opt.step()
            if ep == 0: first = loss.item()
            last = loss.item()
    ok = last < 0.35 or last < 0.30 * first          # tuyệt đối HOẶC giảm >70%
    print(f"  overfit {int(m.sum())} mẫu: NLL {first:.3f} → {last:.3f} "
          f"({last/max(first,1e-9):.0%} ban đầu)  "
          f"{'✓ đường truyền tin và gradient lành mạnh' if ok else '✗ KHÔNG overfit nổi — nghi ngờ theo thứ tự: đặc trưng cds trùng nhau, cạnh sai chiều, nhãn lệch hàng'}")
    return ok

# ----------------------------------------------------------------------
# Cell 4a — METADATA VÀ NHÃN   (sửa lỗi 8: dùng mọi kháng sinh, không chỉ CIP)
import gc, json, collections
import numpy as np, pandas as pd, networkx as nx

df_meta = pd.read_csv(metadata_file)
df_map = pd.read_csv(map_sample_id_to_isolate)
df_merged = df_meta.merge(df_map, left_on="Isolate", right_on="isolate")
print(f"metadata {df_meta.shape} ⋈ map {df_map.shape} → {df_merged.shape}")

VALID = {"S", "I", "R"}
if USE_ALL_DRUGS:
    # cột kháng sinh = cột mà mọi giá trị không rỗng đều nằm trong {S,I,R}
    drugs = []
    for col in df_merged.columns:
        vals = set(df_merged[col].dropna().unique().tolist())
        if vals and vals <= VALID and len(df_merged[col].dropna()) >= 30:
            drugs.append(col)
    if antibiotic not in drugs and antibiotic in df_merged.columns:
        drugs.append(antibiotic)
else:
    drugs = [antibiotic]

# ── KHÁNG SINH LOẠI KHỎI BÀI TOÁN ──────────────────────────────────────────
# TZP (piperacillin-tazobactam) bị loại. Không phải để làm đẹp số liệu — có lý
# do cụ thể, và loại nó ra là quyết định đúng chứ không phải né tránh:
#
#   · 95/1648 mẫu R = 5,8%. AUC-PR 0,130 so với mức ngẫu nhiên 0,061 — chỉ hơn
#     ngẫu nhiên 2,1 lần, trong khi các thuốc khác hơn 3-6 lần.
#   · Trong ma trận tương quan nhãn, TZP gần như ĐỘC LẬP với cả 11 thuốc còn
#     lại (0,03-0,34; các cặp khác lên tới 0,92). Nó không chia sẻ được gì với
#     phần còn lại, nên phân rã u[c,d] = W_c · e_d không có gì để chuyển giao.
#   · Cơ chế kháng TZP ở E. coli khác hẳn ESBL: OXA-1 quá biểu hiện, AmpC di
#     động, TEM kháng chất ức chế. Chính những gene này lại đang bị bộ lọc
#     loại mất, nên tín hiệu thật gần như không có trong đồ thị.
#   · Với trọng số lớp cap=10 và 5,8% dương tính, gradient của TZP ép mô hình
#     hạ ngưỡng cho MỌI thuốc dùng chung phần tử — nó không chỉ tự sai mà còn
#     kéo các thuốc khác sai theo.
#
# Đặt lại thành [] nếu muốn huấn luyện lại cả TZP sau khi đã sửa bộ lọc.
# ── CHÍNH SÁCH VỚI NHÃN I ──────────────────────────────────────────────────
# Metadata giờ có hạng I, nhưng RẤT LỆCH: CET 165/562 (29%), CTZ 73, GEN 21,
# CIP 22, TBM 15, còn CTX/TMP chỉ 4, và AMP/AMX/AMC/CXM = 0. Với 4 mẫu I thì
# ngưỡng θ_I của CTX ước lượng từ gần như không có gì.
#
#   "as_S"  gộp I vào S — cách đọc EUCAST: I = "nhạy, tăng liều", vẫn điều trị
#           được, KHÔNG phải kháng. Đây cũng là cấu hình của các lần chạy
#           trước, nên số liệu so sánh được.
#   "as_R"  gộp I vào R — cách đọc giám sát: "không nhạy" = I + R.
#   "keep"  giữ ba hạng, dùng đầu ra hai ngưỡng.
#   "drop"  bỏ ô nhãn I (coi như thiếu).
#
# Đo được trên dữ liệu thật: "keep" cho bal-acc test 0.910, "as_S" cho 0.924.
# Giữ I làm hiệu năng GIẢM, và CTZ giảm mạnh nhất (0.907 → 0.791, sens
# 0.844 → 0.625) — xem chú thích ở cell chỉ số.
I_POLICY = "as_S"

DROP_DRUGS = ["TZP"]
_dropped = [d for d in drugs if d in DROP_DRUGS]
drugs = [d for d in drugs if d not in DROP_DRUGS]
if _dropped:
    print(f"loại khỏi bài toán: {_dropped}  (xem chú thích trong cell)")
assert drugs, "đã loại hết kháng sinh!"

print(f"kháng sinh dùng để huấn luyện ({len(drugs)}): {drugs}")
if antibiotic not in drugs:
    print(f"! '{antibiotic}' không nằm trong danh sách huấn luyện "
          f"(bị loại hoặc không có cột) — chuyển sang '{drugs[0]}' để đọc kết quả")
    antibiotic = drugs[0]

labels, clade_dict, conflict = {}, {}, 0
for _, row in df_merged.iterrows():
    acc = row["sample_accession"]
    for dr in drugs:
        v = row.get(dr)
        if pd.notna(v) and v in VALID:
            if (acc, dr) in labels and labels[(acc, dr)] != v:
                conflict += 1
            labels[(acc, dr)] = v
    st = row.get("ST", "unknown")
    clade_dict[acc] = str(st) if pd.notna(st) else "unknown"

_n_I = sum(1 for v in labels.values() if v == "I")
if _n_I:
    if I_POLICY == "as_S":
        labels = {k: ("S" if v == "I" else v) for k, v in labels.items()}
    elif I_POLICY == "as_R":
        labels = {k: ("R" if v == "I" else v) for k, v in labels.items()}
    elif I_POLICY == "drop":
        labels = {k: v for k, v in labels.items() if v != "I"}
    _per = collections.Counter(d for (s, d), v in labels.items() if v == "I")
    print(f"nhãn I: {_n_I:,} ô · chính sách '{I_POLICY}' → còn {sum(_per.values()):,}")
    if I_POLICY == "keep":
        print("  phân bố I theo thuốc:", dict(_per))
        _thin = [d for d in drugs if 0 < _per.get(d, 0) < 20]
        if _thin:
            print(f"  ! {_thin} có dưới 20 mẫu I — ngưỡng θ_I của chúng gần như"
                  f" không ước lượng được, chỉ thêm nhiễu.")

samples = list(df_merged["sample_accession"].unique())
print(f"{len(samples):,} mẫu · {len(labels):,} ô nhãn "
      f"(mật độ {len(labels)/max(len(samples)*len(drugs),1):.1%})")
if conflict:
    print(f"  ! {conflict} ô có kiểu hình mâu thuẫn giữa các dòng, lấy dòng cuối")
print(f"{len(set(clade_dict.values())):,} ST khác nhau (dùng làm clade để chia dữ liệu)")

# ── BẢNG 1: CƠ CẤU COHORT ────────────────────────────────────────────────
_cnt = collections.Counter((d, v) for (s_, d), v in labels.items())
emit_csv("t1_cohort", [
    {"drug": d,
     "n_labeled": sum(_cnt[(d, v)] for v in ("S", "I", "R")),
     "n_R": _cnt[(d, "R")], "n_S": _cnt[(d, "S")], "n_I": _cnt[(d, "I")],
     "frac_R": _r4(_cnt[(d, "R")]
                   / max(sum(_cnt[(d, v)] for v in ("S", "I", "R")), 1)),
     "coverage": _r4(sum(_cnt[(d, v)] for v in ("S", "I", "R"))
                     / max(len(samples), 1))}
    for d in drugs], tagged=False)
emit_csv("t1_cohort_totals", [
    {"n_samples": len(samples), "n_drugs": len(drugs),
     "n_label_cells": len(labels),
     "density": _r4(len(labels) / max(len(samples) * len(drugs), 1)),
     "n_ST": len(set(clade_dict.values())),
     "I_policy": I_POLICY, "dropped_drugs": ";".join(DROP_DRUGS),
     "conflicting_cells": conflict}], tagged=False)

del df_meta, df_map, df_merged; gc.collect()

# ----------------------------------------------------------------------
# Cell 4b — VECTOR ĐẶC TRƯNG VÀ ÁNH XẠ cds → gene_family
#
# master_graph KHÔNG chứa nút gene_family, nên quan hệ cds↔family lấy HOÀN TOÀN
# từ clusters_to_seqhashes.json. Dựng `fam_of` ngay ở đây rồi mới giải phóng
# dict lớn — cell 4c và 4d đều cần nó.
with open(node_vec_file) as f:
    node_vecs = json.load(f)
cds = list(node_vecs.keys())
cds_feat = np.array([node_vecs[c] for c in cds], dtype=np.float32)
print(f"cds {len(cds):,} × {cds_feat.shape[1]}")

with open(cluster_gene) as f:
    clusters_to_seq = json.load(f)
families = list(clusters_to_seq.keys())

fam_of, dup = {}, 0                       # seqhash -> cụm
for fam, seqs in clusters_to_seq.items():
    for c in seqs:
        if c in fam_of and fam_of[c] != fam:
            dup += 1
        fam_of[c] = fam
n_orphan_cds = sum(1 for c in cds if c not in fam_of)
print(f"gene_family {len(families):,} · ánh xạ cds→family {len(fam_of):,}"
      + (f"  ! {dup:,} cds thuộc >1 cụm (lấy cụm cuối)" if dup else ""))
if n_orphan_cds:
    print(f"  ! {n_orphan_cds:,}/{len(cds):,} cds không thuộc cụm nào — chúng sẽ "
          f"không có cạnh tới gene_family và luôn rơi vào kênh 'unknown'")

DIM = cds_feat.shape[1]                     # SỬA: không hardcode 256
miss_fam, fam_rows = 0, []
for fam in families:
    hit = next((sq for sq in clusters_to_seq[fam] if sq in node_vecs), None)
    if hit is None:
        miss_fam += 1
        fam_rows.append(np.zeros(DIM, dtype=np.float32))
    else:
        fam_rows.append(np.asarray(node_vecs[hit], dtype=np.float32))
family_feat = np.stack(fam_rows)
print(f"family_feat {family_feat.shape}  ({miss_fam:,} họ không có vector → zero)")

mut_vecs = {}
if _os.path.exists(mutation_vec):
    with open(mutation_vec) as f:
        mut_vecs = json.load(f)
mutations = list(mut_vecs.keys())
_mdim = len(next(iter(mut_vecs.values()))) if mut_vecs else cds_feat.shape[1]
mutation_feat = (np.array([mut_vecs[m] for m in mutations], dtype=np.float32)
                 if mutations else np.zeros((0, _mdim), dtype=np.float32))
print(f"mutation {len(mutations):,} × {_mdim}")

# Chuẩn hoá: TF-IDF thô có dải giá trị rộng, encoder sẽ bão hoà.
for nm, arr in (("cds", cds_feat), ("family", family_feat), ("mutation", mutation_feat)):
    mx = float(np.abs(arr).max()) if arr.size else 0.0
    if mx > 50:
        print(f"  chuẩn hoá {nm}: |x|max {mx:.1f} → chuẩn L2 từng hàng")
for arr in (cds_feat, family_feat, mutation_feat):
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    np.divide(arr, np.maximum(nrm, 1e-8), out=arr)

del node_vecs, clusters_to_seq, mut_vecs, fam_rows; gc.collect()

# ----------------------------------------------------------------------
# Cell 4c — PHÂN RÃ ĐỒ THỊ + DỰNG QUAN HỆ HỌ GENE
#
# master_graph chỉ chứa sample, cds và mutation (cộng nút cây internal). Nút
# gene_family KHÔNG có trong đồ thị, nên bốn quan hệ được lấy từ ba nguồn:
#
#     sample↔cds        ← graph
#     cds↔mutation      ← graph
#     cds→family        ← clusters_to_seqhashes.json  (fam_of, dựng ở cell 4b)
#     mutation→family   ← SUY RA:  mutation → cds → family
#
# LỖI 5. Bản cũ chỉ xét `u` nên giả định chiều cạnh cố định; `read_graphml` trên
# đồ thị vô hướng trả cạnh theo chiều tuỳ ý, phần ngược chiều bị bỏ IM LẶNG.
# LỖI 11. Bản cũ nhận diện nút đột biến bằng `'-M' in u`. Quy tắc đó đụng tên
# gene thật: blaCTX-M-15, blaCTX-M-27, blaNDM-1 đều chứa '-M'. Ở đây KHÔNG đoán
# theo tên — hai danh sách id đã nạp (node_vecs, mutation_vecs) là nguồn chân lý,
# và mọi nút không thuộc danh sách nào đều được ĐẾM (đó là LỖI 6).

G = nx.read_graphml(master_graph)
N_GRAPH_EDGES = G.number_of_edges()
print(f"đồ thị gốc: {G.number_of_nodes():,} nút · {N_GRAPH_EDGES:,} cạnh")

CDS_SET, MUT_SET, FAM_SET = set(cds), set(mutations), set(families)
SAMPLE_PREFIXES = ("SAMEA", "SAMN", "SAMD", "ERS", "SRS", "DRS")

def kind(n: str) -> str:
    # SHIM: a node may declare its kind. The study's GraphML came from a tree
    # build whose sample nodes were ENA accessions, so kinds were guessed from
    # the id prefix; this pipeline writes the kind as a node attribute, so
    # sample ids need not be accessions. Feature-set membership is still tested
    # first, which preserves the dropping of nodes that carry no feature.
    if n not in MUT_SET and n not in CDS_SET and n not in FAM_SET:
        _d = G.nodes[n].get("kind") if n in G.nodes else None
        if _d in ("sample", "internal"):
            return _d
    if n in MUT_SET:                      return "mutation"
    if n in CDS_SET:                      return "cds"
    if n in FAM_SET:                      return "family"    # không kỳ vọng có
    if n.startswith(SAMPLE_PREFIXES):     return "sample"
    if "internal" in n:                   return "internal"
    return "orphan"

kind_count = collections.Counter(kind(n) for n in G.nodes())
print("phân loại nút:", dict(kind_count))
if kind_count["family"]:
    print(f"  (có {kind_count['family']:,} nút gene_family trong đồ thị — vẫn lấy "
          f"cạnh cds→family từ clusters để nhất quán)")
if kind_count["orphan"]:
    print(f"  ! {kind_count['orphan']:,} nút không nằm trong node_vecs / "
          f"mutation_vecs — mọi cạnh chạm chúng sẽ bị bỏ, đếm ở dưới")
if kind_count["sample"] == 0:
    print("  ! Không nhận ra nút mẫu nào. Đối chiếu SAMPLE_PREFIXES với tên thật:",
          list(G.nodes())[:5])

# ── 1. từ graph: sample↔cds và cds↔mutation ────────────────────────────────
sample_cds, cds_mutation = [], []
dropped = collections.Counter()
for a, b in G.edges():
    ka, kb = kind(a), kind(b)
    if "internal" in (ka, kb):
        continue
    pair = frozenset((ka, kb))
    if pair == frozenset(("sample", "cds")):
        s, c = (a, b) if ka == "sample" else (b, a)
        sample_cds.append((s, c, 1.0))
    elif pair == frozenset(("mutation", "cds")):
        m, c = (a, b) if ka == "mutation" else (b, a)
        cds_mutation.append((c, m))
    else:
        dropped[tuple(sorted((ka, kb)))] += 1
del G; gc.collect()

# ── 2. cds→family từ clusters ──────────────────────────────────────────────
cds_family = [(c, fam_of[c]) for c in cds if c in fam_of]

# ── 3. mutation→family SUY RA qua cds ──────────────────────────────────────
# Một đột biến phải neo vào ĐÚNG MỘT họ gene — đó là điều làm cho nút mutation
# có nghĩa (cùng một thay thế trên hai allele khác nhau trỏ về cùng một nút).
# Nếu nhiều đột biến trải trên >1 họ thì định danh đột biến chưa neo theo họ,
# và tầng mutation sẽ không làm được việc của nó.
_mf = {}
for c, m in cds_mutation:
    f = fam_of.get(c)
    if f is not None:
        _mf.setdefault(m, collections.Counter())[f] += 1
mutation_family = [(m, cnt.most_common(1)[0][0]) for m, cnt in _mf.items()]
n_span = sum(1 for cnt in _mf.values() if len(cnt) > 1)
n_nofam = len(mutations) - len(_mf)

print(f"  sample→cds       {len(sample_cds):>12,}   (graph)")
print(f"  cds→mutation     {len(cds_mutation):>12,}   (graph)")
print(f"  cds→family       {len(cds_family):>12,}   (clusters)")
print(f"  mutation→family  {len(mutation_family):>12,}   (suy ra qua cds)")
if n_span:
    print(f"  ! {n_span:,}/{len(_mf):,} đột biến trải trên >1 họ gene — lấy họ "
          f"phổ biến nhất. Nếu tỉ lệ này cao, định danh đột biến chưa neo theo "
          f"họ và tầng mutation mất tác dụng chia sẻ giữa các allele.")
if n_nofam:
    print(f"  ! {n_nofam:,} đột biến không suy ra được họ (cds của chúng không "
          f"thuộc cụm nào hoặc không có cạnh trong graph)")
if dropped:
    tot = sum(dropped.values())
    print(f"  CẠNH BỊ BỎ: {tot:,} ({tot/max(N_GRAPH_EDGES,1):.0%} đồ thị gốc)")
    for k, v in dropped.most_common(8):
        note = "  ← nút không có vector đặc trưng" if "orphan" in k else ""
        print(f"    {k}: {v:,}{note}")

assert sample_cds, (
    "Không có cạnh sample→cds nào.\n"
    "File tên là 'master_TREE_...' nên rất có thể mẫu nối vào NÚT CÂY chứ không "
    "nối thẳng vào cds. Hai cách xử lý:\n"
    "  (a) đi hai bước sample → nút cây → cds, hoặc\n"
    "  (b) lấy quan hệ sample↔cds từ ma trận presence/absence của pan-genome.\n"
    "Xem `phân loại nút` ở trên để biết tên nút thực sự trông thế nào.")

# ----------------------------------------------------------------------
# Cell 4c2 — LỌC ĐỒ THỊ   (MỚI — cell quyết định ở quy mô thật)
#
# Số đo từ dữ liệu thật: 817.995 cds · 1.113.365 đột biến · 14,26 TRIỆU cạnh
# sample→cds, bậc mẫu trung vị 8.588. Ở quy mô đó full-batch không chạy nổi:
# riêng quan hệ 'unknown' đã cần ~5,8 GB chỉ cho forward (x_cds gather 3,6 GB +
# ev/softplus 2,0 GB + argsort của top-k), cộng encoder GATv2 trên 4,28 triệu
# cạnh mutation→cds thêm ~2,2 GB. T4 có 16 GB.
#
# Nhưng lọc KHÔNG chỉ để tiết kiệm bộ nhớ — nó đúng về mặt khoa học:
#   · cds chỉ có ở 1–2 mẫu: không ước lượng được gì từ chúng, chỉ là nhiễu và
#     là nguồn chính của 105.394 vector đặc trưng trùng nhau
#   · cds có ở >95% mẫu: gen lõi, không phân biệt được mẫu nào với mẫu nào,
#     nhưng chi phối phép gộp VÀ là vật mang dòng phát sinh loài chính
#   · nút đột biến bậc 1: không chia sẻ được gì giữa các allele (54% ở dữ liệu
#     của anh) — thông tin của chúng đã nằm sẵn trong vector k-mer của cds

# ── MIỄN LỌC CHO ALLELE ĐÃ ĐƯỢC AMRFinder GỌI TÊN ──────────────────────────
# Lần chạy trước cell 4d báo: khớp 121/457 allele (26%). Tức bộ lọc này đã vứt
# đi 74% chú giải trước khi nó kịp được dùng. Hậu quả đo được: chỉ còn 15/52 ký
# hiệu đột biến, parC_S80I còn 7 allele thay vì 25, và TBM ra 0,0% bằng chứng
# hợp lý vì aac(6')-Ib bị loại.
#
# Lý do lọc (cds hiếm không ước lượng được gì, gen lõi không phân biệt được
# mẫu) KHÔNG áp dụng cho allele đã được curate: blaKPC-2 chỉ có ở 3 mẫu vẫn là
# bằng chứng nhân quả, còn gyrA là gen lõi nhưng chính đột biến trên nó mới là
# thứ ta cần. 457 nút là chi phí bằng 0 so với 817.995.
_amr_ids = set()
try:
    _t = pd.read_csv(amrfinder_tsv, sep="	", dtype=str, usecols=[0]).fillna("")
    _amr_ids = {v.strip() for v in _t.iloc[:, 0] if v.strip()}
    print(f"miễn lọc: {len(_amr_ids):,} allele có trong AMRFinder\n")
except Exception as e:
    print(f"! không đọc được {amrfinder_tsv}: {e}")
    print("  → không có allele nào được miễn lọc\n")

# ── v2: BỘ LỌC NÀY CÒN CẦN KHÔNG, VÀ CẦN PHẦN NÀO ──────────────────────────
# Chú thích ở đầu cell viết cho đồ thị cũ (14,26 triệu cạnh). Với
# sample_seqhash_graph.graphml (7,80 triệu cạnh, chỉ CDS có cụm) thì forward
# full-batch KHÔNG lọc gì cũng chỉ ~3,2 GB theo công thức ước tính ở cuối cell
# này (T4 có 16 GB) — bộ nhớ không còn là lý do. Bốn phần
# của bộ lọc giờ phải đứng bằng lý do khoa học của riêng chúng:
#   MIN_PREV            GIỮ. 291.155/384.838 CDS của đồ thị mới (76%) chỉ có
#                       1–4 mẫu. Allele như vậy không ước lượng được gì và là
#                       định danh của từng mẫu (học thuộc lòng).
#                       NHƯNG nó tạo ra "mất gene giả" nếu nút ::absent tính trên
#                       đồ thị ĐÃ lọc — đó là lỗi ::absent, sửa ở 4d2.
#   MAX_PREV_FRAC       THỪA khi đã có lọc mức họ: allele > 95% mẫu thì họ của nó
#                       cũng > 95%. Giữ cho vô hại (354 CDS, cột hằng số).
#   CORE_FAMILY_FILTER  LỰA CHỌN MÔ HÌNH, không phải vệ sinh dữ liệu. Nó quyết
#                       định cả đầu vào của mô hình LẪN đường cơ sở dòng C/D2
#                       (full_presence chụp SAU bộ lọc): bỏ họ lõi = bỏ biến dị
#                       allele của gen lõi, tức thông tin kiểu cgMLST. Giữ, nói
#                       rõ trong bài, và đo độ nhạy bằng nhánh False.
#   CORE_RESCUE         BỎ (mặc định False). Mục đích cũ — giữ gyrA/parC — giờ do
#                       miễn lọc AMRFinder + nút POINT:: đảm nhận. Nó còn phụ thuộc
#                       im lặng vào tầng mutation trong graphml: đồ thị mới không
#                       có tầng đó nên ngoại lệ tắt, và 36.000 allele lõi biến mất
#                       mà không ai định bỏ — nguồn gây nhiễu của lần so hai đồ thị.
CORE_FAMILY_FILTER = True    # bỏ allele thuộc họ có mặt ở > MAX_PREV_FAM_FRAC mẫu
CORE_RESCUE        = False   # tha allele họ lõi mang đột biến đa hình (cần cạnh
                             # cds→mutation trong graphml; đồ thị mới không có)
REQUIRE_FAMILY     = False   # chỉ giữ CDS thuộc một cụm (trừ allele AMRFinder).
                             # True + graphml CŨ + CORE_RESCUE=False = tách riêng
                             # tác động của việc "bỏ CDS không có cụm"
ABSENT_CARRIERS    = "raw"   # "raw": nút ::absent tính trên đồ thị CHƯA lọc (đúng)
                             # "filtered": hành vi cũ, CHỈ để tái lập số cũ
if ABSENT_CARRIERS not in ("raw", "filtered"):
    raise ValueError("ABSENT_CARRIERS phải là 'raw' hoặc 'filtered'")
for _k in ("CORE_FAMILY_FILTER", "CORE_RESCUE", "REQUIRE_FAMILY"):
    if not isinstance(globals()[_k], bool):
        raise ValueError(f"{_k} phải là True/False")

MIN_PREV          = 5     # bỏ cds có mặt ở dưới 5 mẫu (trừ allele AMRFinder)
MAX_PREV_FRAC     = 0.95  # bỏ cds (allele) có mặt ở trên 95% mẫu
MAX_PREV_FAM_FRAC = 0.95  # bỏ allele thuộc HỌ có mặt ở trên 95% mẫu — trừ khi
                          # allele đó mang đột biến (xem chú thích bên dưới)
MIN_MUT_DEG       = 2     # bỏ nút đột biến chỉ gắn với 1 cds
MUT_MIN_PREV      = 10    # đột biến phải có ở ≥ 10 mẫu mới coi là đa hình
MUT_MAX_PREV_FRAC = 0.25  # và ở ≤ 25% mẫu; trên nữa là khác biệt so với chủng
                          # tham chiếu, không phải biến dị phân biệt được mẫu.
                          # Ở 0.50 thì 394.992/1.113.365 đột biến lọt qua và
                          # ngoại lệ tha 122.113 allele trong khi chỉ bỏ
                          # 40.210 — vẫn tha nhiều hơn bỏ. gyrA S83L có ở
                          # ~25-30% E. coli nên 0.25 vẫn giữ được nó; nếu cell
                          # 4d2 báo 0 nút giả kiểu mutation thì nới lại.

n_s = len(samples)
prev = collections.Counter(c for _, c, _ in sample_cds)
pv = np.array([prev.get(c, 0) for c in cds])
print(f"phân bố độ phổ biến của {len(cds):,} cds trên {n_s:,} mẫu:")
print(f"  chỉ 1 mẫu      {int((pv <= 1).sum()):>10,} ({(pv <= 1).mean():.0%})")
print(f"  < {MIN_PREV} mẫu       {int((pv < MIN_PREV).sum()):>10,} ({(pv < MIN_PREV).mean():.0%})")
print(f"  > 95% mẫu      {int((pv > MAX_PREV_FRAC * n_s).sum()):>10,}")
print(f"  trung vị       {int(np.median(pv)):>10,}")

# ── lọc gen lõi Ở MỨC HỌ, không ở mức allele ────────────────────────────────
# Ở dữ liệu thật, ngưỡng 95% mức allele chỉ bỏ được 424/817.995 cds. Lý do:
# một gen lõi có mặt ở 100% mẫu nhưng bị CHIA RA hàng trăm allele, mỗi allele
# chỉ ở vài % mẫu — không allele nào chạm ngưỡng, nên gen lõi lọt lưới toàn bộ.
# Độ phổ biến phải tính ở mức HỌ: một mẫu "có" họ F nếu nó mang bất kỳ allele
# nào của F.
#
# NGOẠI LỆ: allele của họ lõi mà mang đột biến ĐÁNG KỂ thì phải giữ. Đó chính
# là kênh 'target' — gyrA, parC, rpoB đều là gen lõi 100% mẫu; bỏ chúng đi là bỏ
# luôn toàn bộ cơ chế đột biến điểm, đúng thứ mà thiết kế này nhắm tới.
#
# ── LẦN TRƯỚC TÔI ĐẶT NGOẠI LỆ NÀY SAI ─────────────────────────────────────
# Quy tắc cũ là "có ≥1 đột biến bất kỳ". Kết quả trên dữ liệu thật:
#       allele bị bỏ vì thuộc họ lõi        3.312
#       allele giữ lại vì có đột biến     159.011   ← 98% được tha
# Lý do hiển nhiên khi nhìn lại: hai allele của cùng một họ KHÁC NHAU chính là
# vì có đột biến. "Mang đột biến" đúng với gần như mọi allele lõi, nên ngoại lệ
# nuốt trọn bộ lọc. Tổng cộng cả cell chỉ bỏ được 3.312/817.995 cds.
#
# Ngoại lệ phải dựa trên đột biến CÓ SỨC PHÂN BIỆT, không phải đột biến tồn tại:
# một đột biến có ở 99% mẫu là khác biệt so với chủng tham chiếu, không phải
# biến dị trong quần thể. Đo độ phổ biến của đột biến theo MẪU (qua allele mang
# nó), rồi chỉ tha allele nào mang đột biến nằm trong dải đa hình.
mut_samp = collections.defaultdict(set)
cds_of_mut = collections.defaultdict(list)
for c, m in cds_mutation:
    cds_of_mut[m].append(c)
samples_of_cds = collections.defaultdict(set)
for s, c, _ in sample_cds:
    samples_of_cds[c].add(s)
for m, cl in cds_of_mut.items():
    for c in cl:
        mut_samp[m] |= samples_of_cds[c]

informative_mut = {m for m, ss in mut_samp.items()
                   if MUT_MIN_PREV <= len(ss) <= MUT_MAX_PREV_FRAC * n_s}
print(f"\nđột biến có sức phân biệt ({MUT_MIN_PREV} ≤ số mẫu ≤ "
      f"{MUT_MAX_PREV_FRAC:.0%}): {len(informative_mut):,} / {len(mut_samp):,}")

# ── v2: ẢNH CHỤP THÔ "AI MANG HỌ NÀO", TRƯỚC MỌI BỘ LỌC ──────────────────
# Đây là nguồn DUY NHẤT cho nút <gene>::absent ở cell 4d2. Bản cũ lấy tập mang
# ở cell 4d, tức SAU bộ lọc này, nên mẫu chỉ mang allele hiếm hoặc allele của
# họ lõi bị đếm là "mất gene". Chụp ở đây thì nút ::absent không còn phụ thuộc
# vào MIN_PREV, bộ lọc lõi, hay graphml nào được dùng.
fam_carriers_raw = collections.defaultdict(set)
for s, c, _ in sample_cds:
    f = fam_of.get(c)
    if f is not None:
        fam_carriers_raw[f].add(s)
fam_carriers_raw = dict(fam_carriers_raw)
# vector đại diện của MỌI họ, trước khi cuối cell tỉa họ không còn allele
families_raw, family_feat_raw = list(families), family_feat
fam_prev = fam_carriers_raw          # cùng một thứ; giữ tên cũ cho đoạn dưới

core_fams = ({f for f, ss in fam_prev.items() if len(ss) > MAX_PREV_FAM_FRAC * n_s}
             if CORE_FAMILY_FILTER else set())
mutated_cds = ({c for c, m in cds_mutation if m in informative_mut}
               if CORE_RESCUE else set())
if CORE_RESCUE and not cds_mutation:
    print("  ! CORE_RESCUE=True nhưng graphml KHÔNG có cạnh cds→mutation: ngoại")
    print("    lệ không tha được allele nào. (Đây đúng là chuyện đã xảy ra IM LẶNG")
    print("    với sample_seqhash_graph.graphml ở lần chạy trước.)")

_in_core = {c for c in cds if fam_of.get(c) in core_fams}
drop_core = _in_core - mutated_cds
rescued = len(_in_core & mutated_cds)
print(f"\nlọc mức HỌ (> {MAX_PREV_FAM_FRAC:.0%} mẫu = gen lõi): "
      f"CORE_FAMILY_FILTER={CORE_FAMILY_FILTER} · CORE_RESCUE={CORE_RESCUE}")
print(f"  họ lõi                     {len(core_fams):>10,} / {len(fam_prev):,}")
print(f"  allele bị bỏ vì thuộc họ lõi {len(drop_core):>10,}")
print(f"  allele tha vì có đột biến đa hình {rescued:>10,}")
if not CORE_FAMILY_FILTER:
    print("  (tắt lọc lõi: biến dị allele của gen lõi — thông tin kiểu cgMLST —")
    print("   vào cả mô hình lẫn đường cơ sở kNN C/D2)")
if rescued > 3 * max(len(drop_core), 1):
    print("  ! Ngoại lệ vẫn đang tha nhiều hơn số bị bỏ — siết MUT_MAX_PREV_FRAC")
    print("    xuống (0.30, 0.20) hoặc nâng MUT_MIN_PREV lên rồi chạy lại cell này.")

_nofam = {c for c in cds if c not in fam_of} if REQUIRE_FAMILY else set()

def _passes(c, v):
    return (MIN_PREV <= v <= MAX_PREV_FRAC * n_s and c not in drop_core
            and c not in _nofam)

keep = {c for c, v in zip(cds, pv) if _passes(c, v) or c in _amr_ids}  # ← miễn lọc
_saved = sum(1 for c, v in zip(cds, pv) if c in _amr_ids and not _passes(c, v))
if REQUIRE_FAMILY:
    _n_nofam_cut = sum(1 for c, v in zip(cds, pv)
                       if c in _nofam and c not in _amr_ids
                       and MIN_PREV <= v <= MAX_PREV_FRAC * n_s)
    print(f"  REQUIRE_FAMILY: bỏ thêm {_n_nofam_cut:,} CDS không thuộc cụm nào "
          f"(lẽ ra qua được ngưỡng độ phổ biến)")
print(f"  allele AMRFinder được giữ lại nhờ miễn lọc: {_saved:,}")
kidx = [i for i, c in enumerate(cds) if c in keep]
n_cds_before, n_edge_before = len(cds), len(sample_cds)
cds, cds_feat = [cds[i] for i in kidx], cds_feat[kidx]
cds_set = set(cds)

sample_cds  = [(s, c, w) for s, c, w in sample_cds if c in cds_set]
cds_mutation = [(c, m) for c, m in cds_mutation if c in cds_set]
cds_family   = [(c, f) for c, f in cds_family   if c in cds_set]

# đột biến: giữ nút có bậc >= MIN_MUT_DEG SAU khi đã lọc cds, VÀ đa hình.
# Điều kiện đa hình là mới: 1.113.365 đột biến trên 960 mẫu huấn luyện thì
# phần lớn không thể ước lượng được gì. Giữ lại nút không đa hình chỉ làm
# encoder GATv2 loãng ra.
# ── VAI TRÒ CỦA ĐỘT BIẾN GỌI THEO CONSENSUS ───────────────────────────────
# Tập này KHÔNG còn là nguồn bằng chứng — bằng chứng lấy từ cột POINT của
# AMRFinder ở cell 4d2. Nó chỉ còn hai việc:
#   (a) nuôi ENCODER: hai allele cùng họ khác nhau ở một thay thế thì phải có
#       embedding khác nhau. NHƯNG vector k-mer TF-IDF của cds ĐÃ làm phần lớn
#       việc đó rồi — trình tự khác thì k-mer khác. Phần dôi ra mà nút đột biến
#       thêm được là SỰ CHIA SẺ: hai allele ở HAI HỌ khác nhau mang cùng một
#       thay thế thì trỏ về cùng một nút. Đo được: trung bình 4,5 allele mỗi
#       đột biến, và kênh target_alteration trơ (0,000) cho tới khi có POINT::.
#   (b) làm TẬP ĐỐI CHỨNG ÂM để đo chất lượng vector đột biến và để mở rộng
#       danh mục — việc này KHÔNG thay thế được bằng AMRFinder.
#
# ── ĐỌC TÊN ĐỘT BIẾN MÀ KHÔNG GIẢ ĐỊNH ĐỊNH DẠNG ──────────────────────────
# parse_mut() là chỗ cell 4d2 dựa vào để nối danh mục AMRFinder với các nút
# đột biến của dataset. Bản trước tách tên bằng `id.split("-M-")[-1]`; khi id
# KHÔNG chứa "-M-" thì split trả về NGUYÊN chuỗi, regex trượt, và phép nối ra
# rỗng MÀ KHÔNG KÊU — 0/171 cặp trên dữ liệu thật.
#
# Bản này không giả định dấu phân cách nào. Nó dò một thay thế acid amin
# đứng như một token riêng ở BẤT KỲ đâu trong id, lấy lần khớp CUỐI cùng
# (để `blaCTX-M-15` không bị đọc nhầm), và chấp nhận cả HGVS ba chữ cái.
# Không có ký tự thoát nào trong các biểu thức dưới đây — mọi lớp ký tự
# viết tường minh — nên chúng không thể vỡ khi nhúng vào notebook.
import re as _re

_AA1 = "ACDEFGHIKLMNPQRSTVWY"
_AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
_NOTTOK = "(?<![A-Z0-9])"
_NOTTOK_R = "(?![A-Z0-9])"
_SUB1 = _re.compile(_NOTTOK + "([" + _AA1 + "])([0-9]+)([" + _AA1 + "])" + _NOTTOK_R)
_SUB3 = _re.compile(_NOTTOK + "(" + "|".join(_AA3) + ")([0-9]+)("
                    + "|".join(_AA3) + ")" + _NOTTOK_R)

def parse_mut(mid):
    """-> (gene, aa_from, pos, aa_to); aa_from None nếu không phải thay thế đơn.

    Lấy lần khớp CUỐI: với `groups_blaCTX-M-15` không có lần khớp nào (sau M
    là dấu gạch, không phải chữ cái acid amin), với `groups_gyrA-M-S83L` và
    `gyrA:p.Ser83Leu` và `gyrA_S83L` đều ra ('gyrA', 'S', 83, 'L').
    """
    s = str(mid).strip()
    u = s.upper()
    best = None
    for m in _SUB1.finditer(u):
        best = (m.start(), m.group(1), int(m.group(2)), m.group(3))
    if best is None:
        for m in _SUB3.finditer(u):
            best = (m.start(), _AA3[m.group(1)], int(m.group(2)), _AA3[m.group(3)])
    if best is None:
        return s, None, None, None
    gene = s[: best[0]].rstrip("-_.:|/ ")
    gene = _re.sub("^(groups?|gene|cds|mut|mutation)[-_.:|]", "", gene,
                   flags=_re.IGNORECASE)
    # bỏ đuôi đánh dấu của quy ước đặt tên: `gyrA-M` -> `gyrA`, `gyrA:p` -> `gyrA`
    for _ in range(2):
        _t = _re.search("[-_.:|]([A-Za-z]{1,2})$", gene)
        if not _t:
            break
        gene = gene[: _t.start()]
    gene = gene.rstrip("-_.:|/ ") or s
    return gene, best[1], best[2], best[3]

def _shape(s):
    """Khuôn của một chuỗi: chữ -> A, số -> #, gộp các chuỗi liên tiếp."""
    out = []
    for ch in str(s):
        c = "#" if ch.isdigit() else ("A" if ch.isalpha() else ch)
        if out and out[-1] == c and c in "#A":
            continue
        out.append(c)
    return "".join(out)

# ── CHẨN ĐOÁN: id đột biến thật sự trông như thế nào? ─────────────────────
# Chạy luôn, ở mọi chế độ. Đây là thứ lẽ ra phải có từ đầu: hai lỗi trên đều
# sống sót nhiều phiên chỉ vì không ai in ra một id đột biến nào.
_parsed = [parse_mut(m) for m in mutations]
_ok = [p for p in _parsed if p[1] is not None]
_rate = len(_ok) / max(len(mutations), 1)
print()
print(f"ĐỊNH DẠNG ID ĐỘT BIẾN: đọc được {len(_ok):,}/{len(mutations):,} ({_rate:.1%})")
print("  ví dụ: " + " · ".join(str(m) for m in mutations[:4]))
_shapes = collections.Counter(_shape(m) for m in mutations).most_common(4)
print("  khuôn phổ biến: " + " · ".join(f"{k} ({v:,})" for k, v in _shapes))
if _rate < 0.5:
    print("  ! DƯỚI MỘT NỬA ĐỌC ĐƯỢC. Phép nối AMRFinder ở cell 4d2 dựa vào")
    print("    phép đọc này, nên các nút POINT:: — tức toàn bộ D1 — sẽ SAI.")
    print("    Gửi dòng 'khuôn phổ biến' ở trên để sửa parse_mut.")
elif _rate < 0.95:
    print(f"  ({1 - _rate:.1%} không phải thay thế đơn — indel/trunc là bình thường)")
# ── TẦNG NÚT MUTATION: MẶC ĐỊNH TẮT ──────────────────────────────────────
# Cạnh mutation->cds chỉ là ENCODER: nó làm đột biến thành ĐẶC TRƯNG của nút
# cds, không bao giờ là bằng chứng. Bằng chứng chỉ chạy trên cds->sample.
#
# TẠI SAO MẶC ĐỊNH LÀ 'none'. Nút POINT:: đã chuyển thay thế được curate sang
# phía sample kèm tập mang riêng, nên mọi thứ tầng mutation có thể nói về một
# yếu tố quyết định ĐÃ CURATE thì giờ đã nằm trên đường bằng chứng. Phần còn
# lại của tầng đó là các thay thế KHÔNG curate — 54% ở bậc một, và một thay
# thế dùng chung trong một dòng chính là chỉ dấu dòng phát sinh. Tức là nó
# không thêm cơ chế mà mở một đường cho tín hiệu dòng chảy vào h_c rồi rò
# sang e^(r).
#
# ĐO ĐƯỢC (ghép cặp theo seed, 5 seed, cùng split, cùng POINT pooling):
#   bal-acc     none - all = -0,0040  KTC [-0,0122, +0,0042]   1/5 seed
#   hợp lý cơ chế           = +5,6    KTC [-6,24, +17,44]      3/5 seed
#   lift QRDR               = +5,59   KTC [-3,15, +14,34]      4/5 seed
#   n_eff                   = +0,26   KTC [-0,29, +0,81]
# Một lần chạy trước đó đo cùng trục này cho hợp lý cơ chế -8,74
# KTC [-13,70, -3,78] khi THÊM cạnh mutation — cùng dấu, và KTC loại trừ 0.
# Độ chính xác: hai lần đo đều hoà, điểm ước lượng ngược dấu nhau.
#
# GIỚI HẠN CỦA PHÉP ĐO. Với 5 seed, kiểm định đổi dấu có p_min = 2/2^5 =
# 0,0625 — không thể xuống dưới mức đó dù kết quả sạch 5/5. Muốn xác lập
# chênh lệch 5,6 điểm với sd 9,53 ở lực 80% cần khoảng 23 seed. Nên câu đúng
# hiện nay là "tầng mutation KHÔNG chịu lực", chưa phải "nó có hại".
#
# Giữ công tắc để ablation trong bài còn tái lập được. 'all' bật lại tầng đó.
MUTATION_MODE = _A.mutation_mode
if MUTATION_MODE not in ("all", "none"):
    raise ValueError(f"MUTATION_MODE={MUTATION_MODE!r} không hợp lệ. "
                     "Chọn: all / none")

mdeg = collections.Counter(m for _, m in cds_mutation)
keep_m = {m for m, d in mdeg.items()
          if d >= MIN_MUT_DEG and m in informative_mut}
_n_base = len(keep_m)

if MUTATION_MODE == "none":
    keep_m = set()
    print("  MUTATION_MODE='none': bỏ hẳn cạnh mutation->cds khỏi encoder")
else:
    print(f"  MUTATION_MODE='all': giữ {len(keep_m):,} đột biến làm đặc trưng encoder")

midx = [i for i, m in enumerate(mutations) if m in keep_m]
n_mut_before = len(mutations)
mutations, mutation_feat = [mutations[i] for i in midx], mutation_feat[midx]
cds_mutation    = [(c, m) for c, m in cds_mutation    if m in keep_m]
mutation_family = [(m, f) for m, f in mutation_family if m in keep_m]

# họ gene: chỉ giữ họ còn được tham chiếu
used_f = {f for _, f in cds_family} | {f for _, f in mutation_family}
fidx = [i for i, f in enumerate(families) if f in used_f]
n_fam_before = len(families)
families, family_feat = [families[i] for i in fidx], family_feat[fidx]

print(f"\nsau khi lọc:")
print(f"  cds        {n_cds_before:>10,} → {len(cds):>10,}  ({len(cds)/max(n_cds_before,1):.1%})")
print(f"  mutation   {n_mut_before:>10,} → {len(mutations):>10,}  ({len(mutations)/max(n_mut_before,1):.1%})")
print(f"  family     {n_fam_before:>10,} → {len(families):>10,}")
print(f"  sample→cds {n_edge_before:>10,} → {len(sample_cds):>10,}  "
      f"({len(sample_cds)/max(n_edge_before,1):.1%})")
print(f"  bậc mẫu trung bình {len(sample_cds)/max(n_s,1):,.0f} cds/mẫu")

# ── ước tính bộ nhớ đỉnh, TRƯỚC khi chạm GPU ────────────────────────────────
E, D, H = len(sample_cds), len(drugs), 64
peak = E * H * 4 + E * D * 4 * 3 + E * 8 * 2 + len(cds_mutation) * H * 4 * 2
print(f"\nước tính bộ nhớ đỉnh cho forward full-batch: ~{peak/1e9:.1f} GB "
      f"(E={E:,}, D={D}, H={H})")
if peak > 9e9:
    print("  ✗ VƯỢT GPU 16 GB. Siết MIN_PREV lên (10, 20, 50) rồi chạy lại cell này,")
    print("    hoặc giảm số thuốc, hoặc chuyển sang NeighborLoader mini-batch.")
elif peak > 5e9:
    print("  ! Sát trần. Nếu OOM thì siết MIN_PREV lên.")
else:
    print("  ✓ vừa GPU 16 GB.")

# ── BẢNG 2: ĐỒ THỊ TRƯỚC VÀ SAU LỌC ──────────────────────────────────────
emit_csv("t2_graph_filter", [
    {"entity": "cds",        "before": n_cds_before,  "after": len(cds)},
    {"entity": "mutation",   "before": n_mut_before,  "after": len(mutations)},
    {"entity": "gene_family","before": n_fam_before,  "after": len(families)},
    {"entity": "edge_sample_cds",  "before": n_edge_before,
     "after": len(sample_cds)},
    {"entity": "edge_cds_mutation", "before": "", "after": len(cds_mutation)},
], tagged=True)

del prev, pv, keep, kidx, cds_set, mdeg, keep_m, midx, used_f, fidx
del fam_prev, core_fams, mutated_cds, drop_core, cds_of_mut, samples_of_cds
del _in_core, _nofam       # fam_carriers_raw, family_feat_raw: cell 4d2 dùng rồi xoá
gc.collect()

# ----------------------------------------------------------------------
# Cell 4d — GÁN KÊNH CƠ CHẾ   (DỰNG LẠI TỪ DANH SÁCH CARD)
#
# Bảng dưới đây chuyển thẳng từ ecoli_amr_genes_CARD_2.csv. Khác bản regex cũ ở
# bốn điểm, và điểm 2 mới là điểm quan trọng nhất:
#
#   1. Từ vựng kênh theo ĐÚNG bản thể Resistance Mechanism của CARD, nên khi
#      anh chạy RGI thật, cột `Resistance Mechanism` ghép vào không cần map.
#
#   2. Mỗi gene có thêm KIỂU BẰNG CHỨNG — trục thứ hai mà bản cũ hoàn toàn
#      không có, và là lý do trục đột biến đang trơ. Cùng một gene, bằng chứng
#      nằm ở chỗ khác nhau:
#        presence   mang gene là bằng chứng      (blaCTX-M trên plasmid)
#        mutation   gene có ở 100% mẫu, chỉ ĐỘT BIẾN mới là bằng chứng (gyrA)
#        absence    MẤT/hỏng gene mới là bằng chứng (ompF, nfsA — cần allele giả)
#        expression biến thể promoter/điều hoà là bằng chứng (ampC, marR)
#        intrinsic  có ở mọi mẫu, chỉ mức biểu hiện phân biệt (acrAB, tolC)
#      Gán gyrA vào kênh 'target' rồi cho SỰ CÓ MẶT của nó làm bằng chứng là
#      vô nghĩa: mọi E. coli đều có gyrA. Đó chính là lý do cột target ra
#      0.000 ở 8/12 thuốc trong lần chạy trước.
#
#   3. Mỗi gene có LỚP THUỐC, để đối chiếu đóng góp của mô hình với vi sinh học
#      thay vì đọc bằng mắt.
#
#   4. Regex siết chặt. Bản cũ có false positive nặng, không cái nào bị phát
#      hiện vì không có test:
#        mur[a-g]   bắt murB..murG — gene tổng hợp peptidoglycan THIẾT YẾU
#        sul        bắt sulA — gene ức chế phân bào của đáp ứng SOS
#        omp[cfkaw] bắt ompA/ompW — không phải cổng vào của β-lactam
#        pbp        bắt pbp1a/pbp2/pbp4… — chỉ PBP3/ftsI mới liên quan
#      Trên bộ 59 tên đối chứng âm, bản cũ gán nhầm 24. Mỗi cái đẩy một gene
#      lõi vào kênh cơ chế, và gene lõi thì có ở mọi mẫu ⇒ kênh đó thành cột
#      hằng số. Bản này gán nhầm 0/59.
import re

INACT, EFFLUX = "inactivation", "efflux"
T_ALT, T_REP, T_PROT = "target_alteration", "target_replacement", "target_protection"
PERM, ABSENCE = "permeability", "absence"
BG, UNK = "background", "unknown"

# 12 kháng sinh trong panel → lớp thuốc CARD
DRUG_CLASS = {
    "CTZ": {"cephalosporin"}, "CTX": {"cephalosporin"},
    "CXM": {"cephalosporin"}, "CET": {"cephalosporin"},
    "AMP": {"penam"}, "AMX": {"penam"},
    "AMC": {"penam", "cephalosporin"}, "TZP": {"penam", "cephalosporin"},
    "GEN": {"aminoglycoside"}, "TBM": {"aminoglycoside"},
    "TMP": {"diaminopyrimidine", "sulfonamide"},
    "CIP": {"fluoroquinolone"},
}

# (regex trên tên ĐÃ CHUẨN HOÁ, kênh, kiểu bằng chứng, lớp thuốc)
# THỨ TỰ QUAN TRỌNG: quy tắc hẹp đứng trước quy tắc rộng.
_R = [
    # β-lactamase thu nạp
    (r"^(bla)?ctxm", INACT, "presence", {"cephalosporin", "penam"}),
    (r"^(bla)?shv",  INACT, "presence", {"cephalosporin", "penam", "carbapenem"}),
    (r"^(bla)?tem",  INACT, "presence", {"cephalosporin", "penam", "monobactam"}),
    (r"^(bla)?oxa",  INACT, "presence", {"cephalosporin", "penam", "carbapenem"}),
    (r"^(bla)?kpc",  INACT, "presence", {"carbapenem", "cephalosporin", "penam"}),
    (r"^(bla)?ndm",  INACT, "presence", {"carbapenem", "cephalosporin", "penam"}),
    (r"^(bla)?vim",  INACT, "presence", {"carbapenem", "cephalosporin", "penam"}),
    (r"^(bla)?imp\d", INACT, "presence", {"carbapenem", "cephalosporin", "penam"}),
    (r"^(bla)?ges",  INACT, "presence", {"carbapenem", "cephalosporin", "penam"}),
    (r"^(bla)?cmy",  INACT, "presence", {"cephamycin", "cephalosporin", "penam"}),
    (r"^(bla)?dha\d", INACT, "presence", {"cephalosporin", "cephamycin"}),
    (r"^(bla)?(fox|acc|act|mir)\d", INACT, "presence",
     {"cephalosporin", "cephamycin", "penam"}),
    # ampC NHIỄM SẮC THỂ: mọi E. coli đều có ⇒ bằng chứng là promoter
    (r"^(bla)?ampc$", INACT, "expression", {"cephalosporin", "penam"}),
    # aminoglycoside
    (r"^aac6", INACT, "presence", {"aminoglycoside", "fluoroquinolone"}),
    (r"^aac3", INACT, "presence", {"aminoglycoside"}),
    (r"^aph[36]", INACT, "presence", {"aminoglycoside"}),
    (r"^aada", INACT, "presence", {"aminoglycoside"}),
    (r"^ant[23]", INACT, "presence", {"aminoglycoside"}),
    (r"^(arma|npma|rmt[abcdefgh])", T_ALT, "presence", {"aminoglycoside"}),
    # quinolone
    (r"^qnr", T_PROT, "presence", {"fluoroquinolone"}),
    (r"^(qepa|oqx[ab])", EFFLUX, "presence", {"fluoroquinolone"}),
    (r"^gyr[ab]$", T_ALT, "mutation", {"fluoroquinolone"}),
    (r"^par[ce]$", T_ALT, "mutation", {"fluoroquinolone"}),
    # folate
    (r"^dfr[ab]\d", T_REP, "presence", {"diaminopyrimidine"}),
    (r"^sul[123]$", T_REP, "presence", {"sulfonamide"}),
    (r"^folp$", T_ALT, "mutation", {"sulfonamide"}),
    # đích β-lactam nhiễm sắc thể
    (r"^(ftsi|pbp3)$", T_ALT, "mutation", {"cephalosporin", "carbapenem", "penam"}),
    # porin / mất chức năng
    (r"^omp[cf]$", PERM, "absence", {"cephalosporin", "carbapenem", "penam"}),
    (r"^(uhp[ta]|glpt)$", ABSENCE, "absence", {"phosphonic acid"}),
    (r"^nfs[ab]$", ABSENCE, "absence", {"nitrofuran"}),
    (r"^mura$", T_ALT, "mutation", {"phosphonic acid"}),
    # điều hoà efflux
    (r"^mar[rab]$", EFFLUX, "expression", {"fluoroquinolone", "cephalosporin", "penam"}),
    (r"^sox[rs]$", EFFLUX, "expression", {"fluoroquinolone", "cephalosporin", "penam"}),
    (r"^rob$", EFFLUX, "expression", {"fluoroquinolone", "cephalosporin"}),
    (r"^acr[rz]$", EFFLUX, "expression", {"fluoroquinolone", "cephalosporin", "penam"}),
    # bơm đẩy nội tại
    (r"^acr[abdefs]$", EFFLUX, "intrinsic", {"fluoroquinolone", "cephalosporin", "penam"}),
    (r"^tolc$", EFFLUX, "intrinsic", {"fluoroquinolone", "cephalosporin", "penam"}),
    (r"^(mdfa|emr[abdeky])$", EFFLUX, "intrinsic", {"fluoroquinolone", "tetracycline"}),
    (r"^mdt[a-p]$", EFFLUX, "intrinsic", {"fluoroquinolone"}),
    # ngoài panel 12 thuốc, vẫn gán để kênh 'background' sạch
    (r"^tet[abcdegkl]$", EFFLUX, "presence", {"tetracycline"}),
    (r"^tet[mo]$", T_PROT, "presence", {"tetracycline"}),
    (r"^tetx$", INACT, "presence", {"tetracycline", "glycylcycline"}),
    (r"^cat[ab]\d*$", INACT, "presence", {"phenicol"}),
    (r"^(flor|cmla)", EFFLUX, "presence", {"phenicol"}),
    (r"^mph[a-e]$", INACT, "presence", {"macrolide"}),
    (r"^erm[abcfgtx]$", T_ALT, "presence", {"macrolide"}),
    (r"^ere[ab]\d*$", INACT, "presence", {"macrolide"}),
    # lipid A / colistin
    # CSV ghi pmrB/basRS và phoP/phoQ là 'bơm đẩy' — đó là do trường
    # CARD_AMR_Gene_Family bị ghép chuỗi có 'efflux pump'. Sinh học của chúng
    # là sửa đổi lipid A, cùng cơ chế với eptA/arnT mà CSV lại ghi 'thay đổi
    # đích'. Chuẩn hoá về target_alteration cho nhất quán.
    (r"^mcr\d*", T_ALT, "presence", {"peptide"}),
    (r"^(pmr[ab]|bas[rs])$", T_ALT, "mutation", {"peptide"}),
    (r"^pho[pq]$", T_ALT, "mutation", {"peptide"}),
    (r"^(epta|arn[at])$", T_ALT, "expression", {"peptide"}),
    # fosfomycin / rifamycin — CSV ghi rõ E. coli KHÔNG có fosA nội tại, chỉ
    # có fosA3 thu nạp, nên quy tắc đòi có chữ số.
    (r"^fosa\d", INACT, "presence", {"phosphonic acid"}),
    (r"^arr\d*$", INACT, "presence", {"rifamycin"}),
    (r"^rpob$", T_ALT, "mutation", {"rifamycin"}),
    # rRNA
    (r"^(16s|16rrs[a-h]?|rrs[a-h]?)$", T_ALT, "mutation", {"aminoglycoside"}),
    (r"^(23s|23rrl[a-h]?|rrl[a-h]?)$", T_ALT, "mutation", {"macrolide"}),
]
RULES = [(re.compile(p), c, e, d) for p, c, e, d in _R]

_SPECIES = re.compile(
    r"^(abau|bbac|bdol|bbur|cjej|cdif|ctra|eclo|ecol|hinf|hpin|hpyl|kaer|kleb|"
    r"kpne|mcat|mfer|mgen|mhom|mlep|mmor|mtub|ngon|paer|saur|sent|spyo|sser)_")
_DRUGSFX = re.compile(r"_(flo|amu|bla|rif|slf|dao|fof|nit|mac|mult|cst|kan|neo|"
                      r"par|genc|g418|mxf|amx)$")

def normalise(name):
    """Bỏ MỌI ký tự không phải chữ/số. Nhờ vậy `blaCTX-M-15` thành `blactxm15`
    và va chạm '-M' với quy ước đặt tên đột biến biến mất hẳn — đúng cái lỗi
    KeyError 'groups_blaCTX-M-15' đã gặp."""
    t = (name or "").strip().lower()
    t = re.sub(r"^(groups?|porin|gene|cds)_", "", t)
    cands = [t]
    # Nút đột biến đặt tên `<họ>-M-<thay đổi>`. Giữ CẢ dạng cắt lẫn dạng đủ:
    # `gyrA-M-S83L` cần cắt để ra `gyra`, còn `blaCTX-M-15` thì KHÔNG được cắt.
    # Đã kiểm tra không dạng nào khớp nhầm sang quy tắc của dạng kia.
    if "-m-" in t:
        cands.append(t.split("-m-")[0])
    if _SPECIES.match(t):
        cands.append(_SPECIES.sub("", t))
    cands += [_DRUGSFX.sub("", c) for c in list(cands)]
    out = []
    for c in cands:
        c = re.sub(r"[^a-z0-9]", "", c)
        if c and c not in out:
            out.append(c)
            base = re.sub(r"\d+$", "", c)
            if base and base != c and base not in out:
                out.append(base)
    return out

def classify(name):
    """→ (kênh, kiểu bằng chứng, lớp thuốc)."""
    for cand in normalise(name):
        for rx, ch, ev, dc in RULES:
            if rx.search(cand):
                return ch, ev, dc
    return BG, "presence", set()

# ── NGUỒN CHÚ GIẢI CHÍNH: AMRFinderPlus, MỨC ALLELE ────────────────────────
# Cột 'Protein id' của AMRFinder chính là seqhash = id của cds. Nghĩa là chú
# giải đến THẲNG từng allele, không phải qua họ gene. Bỏ hẳn một tầng gián tiếp
# và một nguồn sai (một họ có thể chứa cả allele kháng lẫn allele nhạy).
#
# Hai cột quyết định:
#   Subtype = AMR    → gene thu nạp; SỰ CÓ MẶT là bằng chứng
#   Subtype = POINT  → đột biến điểm; AMRFinder nói rõ allele nào mang đột biến
#                      nào (gyrA_S83L, parC_E84V...). Đây là DANH MỤC ĐỘT BIẾN
#                      KHÁNG THUỐC ĐÃ ĐƯỢC CURATE — thay hẳn cho việc suy đoán
#                      theo độ phổ biến ở cell 4c2.
#   Type = STRESS / Subtype = BIOCIDE → không liên quan 12 kháng sinh → nền.
amr_tab = pd.read_csv(amrfinder_tsv, sep="\t", dtype=str).fillna("")
amr_tab.columns = [c.strip() for c in amr_tab.columns]
# AMRFinderPlus 4.0 đổi tên cột ('Type' → 'Element type', 'Subtype' → 'Element
# subtype', 'Gene symbol' → 'Element symbol'). Đưa về tên mà đoạn dưới đọc.
# Thiếu bước này thì với AMRFinderPlus ≥ 4.0 không dòng nào được nhận là AMR
# hay POINT: không nút POINT::, kênh cơ chế gần như rỗng, mà không có lỗi nào.
# File định dạng cũ (như của lần chạy nghiên cứu) đi qua không đổi.
_AMRF_ALIASES = {"Element type": "Type", "Element subtype": "Subtype",
                 "Protein identifier": "Protein id"}
amr_tab = amr_tab.rename(columns={k: v for k, v in _AMRF_ALIASES.items()
                                  if k in amr_tab.columns
                                  and v not in amr_tab.columns})
_pid = "Protein id" if "Protein id" in amr_tab.columns else amr_tab.columns[0]
_sym = "Element symbol" if "Element symbol" in amr_tab.columns else "Gene symbol"

# Lớp thuốc AMRFinder → 12 kháng sinh trong panel.
# Subclass mịn hơn Class nên ưu tiên; token nào không nhận ra thì bỏ qua.
# PHỔ β-LACTAMASE LÀ LỒNG NHAU, và Subclass của AMRFinder chỉ ghi lớp PHÂN
# BIỆT chứ không ghi hết phổ. blaCTX-M-15 ghi 'CEPHALOSPORIN' nhưng nó thuỷ
# phân ampicillin còn mạnh hơn cefotaxime. Nếu lấy nguyên Subclass thì AMP/AMX
# mất hết bằng chứng hợp lý (đo được: 6,1%).
#   penicillinase (blaTEM-1)  ⊂ AMP, AMX
#   ESBL (CTX-M, SHV-12)      ⊂ AMP, AMX + 4 cephalosporin
#   carbapenemase (NDM, KPC)  ⊂ tất cả
# NHƯNG chất ức chế phân biệt được: ESBL BỊ clavulanate/tazobactam ức chế nên
# KHÔNG kể vào AMC/TZP; AmpC di động (CMY/DHA/ACT/FOX) và OXA-1 thì KHÔNG bị ức
# chế nên có kể — xử lý bằng ghi đè theo ký hiệu gene ở dưới.
_CEPH = {"CTZ", "CTX", "CXM", "CET"}
_PEN = {"AMP", "AMX"}
_INH = {"AMC", "TZP"}
AMRF_TO_DRUG = {
    "CEPHALOSPORIN": _CEPH | _PEN,
    "CEFTIBUTEN": _CEPH | _PEN,
    "CARBAPENEM": _CEPH | _PEN | _INH,
    "BETA-LACTAM": _PEN,
    "AMPICILLIN": _PEN,
    "AMOXICILLIN": _PEN,
    "QUINOLONE": {"CIP"}, "FLUOROQUINOLONE": {"CIP"}, "CIPROFLOXACIN": {"CIP"},
    "GENTAMICIN": {"GEN"}, "TOBRAMYCIN": {"TBM"},
    "AMINOGLYCOSIDE": {"GEN", "TBM"},
    # aph(3'')-Ib / aph(6)-Id là STREPTOMYCIN, aph(3')-Ia là KANAMYCIN — chúng
    # KHÔNG gây kháng gentamicin/tobramycin. Nhưng chúng nằm cùng integron với
    # aac(3), nên nếu tính là "hợp lý" thì chính hiệu ứng đồng-mang mà chỉ số
    # này sinh ra để đo sẽ bị che mất. Ánh xạ về RỖNG, có chủ đích.
    "STREPTOMYCIN": set(), "KANAMYCIN": set(), "SPECTINOMYCIN": set(),
    "TRIMETHOPRIM": {"TMP"},
    # TMP = trimethoprim đơn, không phải co-trimoxazole. sul1/sul2 gây kháng
    # sulfamethoxazole chứ không gây kháng trimethoprim; chúng nằm cùng
    # integron lớp 1 với dfrA. Ánh xạ rỗng vì cùng lý do trên.
    # Nếu nhãn TMP của anh THỰC SỰ là SXT thì đổi dòng dưới thành {"TMP"}.
    "SULFONAMIDE": set(),
    "MULTIDRUG": {"CIP", "AMP", "AMX", "CTZ", "CTX", "CXM", "CET"},
}

def _drugs_of(cls, sub):
    """Subclass thắng NẾU nhận ra được — kể cả khi nó ánh xạ về rỗng.

    Phân biệt hai trường hợp là điểm mấu chốt: Subclass 'STREPTOMYCIN' được
    nhận ra và cố ý ánh xạ về rỗng, còn Subclass lạ thì mới rơi xuống Class.
    Nếu chỉ kiểm tra `if out:` thì aph(6)-Id (Subclass STREPTOMYCIN, Class
    AMINOGLYCOSIDE) sẽ rơi xuống Class và bị tính là gây kháng GEN/TBM — sai,
    và đúng loại sai làm hỏng chỉ số hợp lý.
    """
    for field in (sub, cls):
        out, known = set(), False
        for tok in re.split(r"[/,]", (field or "").upper()):
            tok = tok.strip()
            for k, v in AMRF_TO_DRUG.items():
                if tok == k or tok.startswith(k):
                    out |= v
                    known = True
        if known:
            return out
    return set()

amr_of_cds, point_of_cds = {}, collections.defaultdict(list)
for _, r in amr_tab.iterrows():
    cid, sym = r[_pid].strip(), r[_sym].strip()
    if not cid or not sym:
        continue
    is_point = r.get("Subtype", "").strip().upper() == "POINT"
    is_amr = r.get("Type", "").strip().upper() == "AMR" and         r.get("Subtype", "").strip().upper() in ("AMR", "POINT")
    gene = sym.split("_")[0] if is_point else sym
    ch, ev, _dc = classify(gene)
    if not is_amr:                     # STRESS / BIOCIDE — không thuộc 12 thuốc
        ch, ev = BG, "presence"
    elif is_point:
        ev = "mutation"
        if ch in (BG, UNK):            # quy tắc chưa biết gene này
            ch = T_ALT
        point_of_cds[cid].append(sym)
    else:
        ev = "presence"
        if ch in (BG, UNK):
            ch = INACT                 # gene AMR thu nạp mà quy tắc chưa có
    dcs = _drugs_of(r.get("Class", ""), r.get("Subclass", ""))
    # ghi đè theo ký hiệu: enzyme KHÔNG bị chất ức chế khoá thì mới tính cho
    # AMC/TZP. Đây đúng là cơ chế kháng TZP ở E. coli (AmpC di động, OXA-1,
    # TEM kháng chất ức chế) — thuốc mà mô hình đang hỏng nặng nhất.
    _l = sym.lower()
    if re.match(r"^bla(cmy|dha|act|fox|mir|acc)", _l) or _l.startswith("blaoxa"):
        dcs |= _INH
    # ── TEM KHÁNG CHẤT ỨC CHẾ (IRT) ────────────────────────────────────────
    # AMRFinder gán TẤT CẢ blaTEM là Subclass 'BETA-LACTAM', không phân biệt
    # được TEM-1 (penicillinase thường, bị clavulanate khoá) với TEM-30/-31/
    # -33/-34/-35/-37/-40 (IRT — clavulanate KHÔNG khoá được). Cả 7 biến thể
    # IRT đó đều có trong file của anh, và chúng chính là cơ chế kháng AMC.
    # Không tách ra thì mọi bằng chứng AMC thật bị tính là 'sai lớp'.
    _IRT = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 45, 51, 59,
            65, 73, 74, 76, 77, 78, 79, 80, 81, 82, 83, 84, 103, 122, 145, 146}
    _CMT = {50, 68, 89, 109, 121, 151, 152, 158}   # complex mutant TEM
    _m = re.match(r"^blatem-(\d+)$", _l)
    if _m and int(_m.group(1)) in (_IRT | _CMT):
        dcs |= {"AMC", "TZP"}
    if _l in ("blashv-10", "blashv-49", "blashv-56", "blashv-72"):
        dcs |= {"AMC", "TZP"}
    # Aminoglycoside: Subclass của AMRFinder cũng chỉ ghi lớp phân biệt.
    # aac(3)-II/-IV bất hoạt CẢ gentamicin lẫn tobramycin; aac(6')-Ib bất hoạt
    # tobramycin/amikacin nhưng KHÔNG gentamicin. Lần trước TBM ra 0,0% bằng
    # chứng hợp lý một phần vì chỗ này.
    if re.match(r"^aac\(3\)-(ii|iv)", _l):
        dcs |= {"GEN", "TBM"}
    elif re.match(r"^aac\(6.\)-i", _l):
        dcs |= {"TBM"}
        dcs -= {"GEN"}
    prev = amr_of_cds.get(cid)
    # một allele có thể có nhiều dòng; gộp lại, ưu tiên POINT
    if prev is None or (ev == "mutation" and prev[1] != "mutation"):
        amr_of_cds[cid] = (ch, ev, dcs, sym)
    else:
        amr_of_cds[cid] = (prev[0], prev[1], prev[2] | dcs, prev[3])

print(f"AMRFinderPlus: {len(amr_tab):,} dòng · {len(amr_of_cds):,} allele có chú giải")
_ncov = sum(1 for c in cds if c in amr_of_cds)
print(f"  khớp với cds trong đồ thị: {_ncov:,} / {len(amr_of_cds):,} allele "
      f"({_ncov/max(len(amr_of_cds),1):.0%})")
if _ncov == 0:
    print("  ✗ KHÔNG khớp được allele nào! 'Protein id' của AMRFinder phải là")
    print("    seqhash giống id cds. Kiểm tra lại cột đầu của file TSV.")
elif _ncov < 0.5 * len(amr_of_cds):
    print("  ! Khớp dưới một nửa. Phần lớn allele AMR có thể đã bị cell lọc 4c2")
    print("    loại (MIN_PREV). Cân nhắc miễn lọc cho allele có trong AMRFinder.")
_np = sum(1 for c in cds if c in point_of_cds)
print(f"  trong đó allele mang đột biến điểm đã curate: {_np:,}")

# ── TÊN HỌ GENE: nguồn PHỤ, chỉ dùng cho allele AMRFinder không nhắc tới ────
_ID_ONLY = re.compile(r"^(groups?_)?[\d_]+$")
fam_names = sorted({fam_of.get(c, "") for c in cds} - {""})
readable = [f for f in fam_names if not _ID_ONLY.match(f.strip().lower())]
print(f"\ntên họ gene (nguồn phụ): {len(fam_names):,} họ · "
      f"đọc được {len(readable):,} ({len(readable)/max(len(fam_names),1):.0%})")

cds_channel, cds_evidence, cds_drugclass, cds_amrname = {}, {}, {}, {}
# Kênh mà QUY TẮC muốn gán, giữ riêng khỏi kênh thực tế. Allele đi qua
# nhánh dự phòng bị hạ xuống nền, nhưng nút giả F::absent dựng từ chúng
# phải vào ĐÚNG kênh cơ chế (ompF → permeability), không phải vào nền.
cds_channel_hint = {}
n_from_amrf = n_from_rule = 0
for c in cds:
    if c in amr_of_cds:                                  # 1. AMRFinder thắng
        ch, ev, dc, sym = amr_of_cds[c]
        cds_channel[c], cds_evidence[c] = ch, ev
        cds_drugclass[c], cds_amrname[c] = dc, sym
        n_from_amrf += 1
        continue
    nm = fam_of.get(c, "")                               # 2. tên họ, nguồn phụ
    if not nm or _ID_ONLY.match(nm.strip().lower()):
        cds_channel[c], cds_evidence[c], cds_drugclass[c] = UNK, "presence", set()
    else:
        ch, ev, dc = classify(nm)
        # AMRFinder đã soi TỪNG allele; nếu nó không gọi allele này là AMR thì
        # tên họ không đủ để lật lại. Giữ kênh cho encoder, nhưng hạ về nền.
        cds_channel_hint[c] = ch                 # kênh quy tắc muốn, giữ lại
        if ch not in (BG, UNK):
            n_from_rule += 1
            ch = BG
        # quy tắc trả TÊN LỚP THUỐC CARD, AMRFinder trả MÃ THUỐC — quy hết về
        # mã thuốc để cell 4h so sánh được (trước đây giao luôn rỗng ⇒ 0%)
        cds_channel[c], cds_evidence[c] = ch, ev
        cds_drugclass[c] = {d for d, cl in DRUG_CLASS.items() if cl & dc}
    cds_amrname[c] = nm

print(f"\nnguồn gán kênh: AMRFinder {n_from_amrf:,} allele · "
      f"quy tắc tên họ hạ xuống nền {n_from_rule:,}")
print("  (AMRFinder soi từng allele; allele nó KHÔNG gọi là AMR thì tên họ đọc")
print("   được cũng không đủ để lật lại — acrB hoang dại không phải yếu tố kháng)")

dist = collections.Counter(cds_channel.values())
print("\nphân bố kênh:")
for ch in CHANNELS:
    if dist.get(ch):
        print(f"  {ch:<20}{dist[ch]:>10,}")
amr = sum(v for k, v in dist.items() if k not in (BG, UNK))
print(f"  {'— yếu tố kháng thuốc':<20}{amr:>10,} ({amr/max(len(cds),1):.2%} số cds)")

edist = collections.Counter(cds_evidence[c] for c in cds
                            if cds_channel[c] not in (BG, UNK))
print("\nkiểu bằng chứng của các yếu tố kháng thuốc:", dict(edist))

# ── GENE THU NẠP CÓ BỊ BỎ SÓT KHÔNG? ───────────────────────────────────────
# Lần chạy vừa rồi: kênh 'inactivation' chỉ có 48 cds và chỉ 42 phần tử thuộc
# kiểu bằng chứng 'presence', trong khi 4 cephalosporin đều chỉ nhận ~1% bằng
# chứng đúng lớp thuốc. Với cohort có 17% CTX-R và 70% AMP-R thì β-lactamase
# thu nạp PHẢI nhiều hơn thế nhiều.
#
# Giả thuyết: Prokka/Panaroo đặt tên tốt cho gene NHIỄM SẮC THỂ (nên efflux và
# target dò được) nhưng đặt tên kém cho gene THU NẠP trên plasmid — chúng ra
# 'hypothetical protein' hoặc chỉ có locus tag. Đó đúng là việc mà
# AMRFinderPlus/abricate/RGI sinh ra để làm, còn Prokka thì không.
#
# Kiểm tra thẳng: tìm trong TÊN HỌ những từ khoá AMR mà bộ quy tắc KHÔNG bắt.
_AMR_HINT = re.compile(
    r"(bla|tem|shv|ctx|oxa|kpc|ndm|vim|imp|ges|cmy|dha|ampc|carbapenem|"
    r"lactamas|aac|aph|aad|ant\d|arma|rmt|qnr|qep|oqx|dfr|sul\d|tet[a-z]|"
    r"cat[ab]|flor|cmla|mph|erm|ere|mcr|fosa|arr|resist)", re.I)
_missed = sorted({f for f in readable
                  if _AMR_HINT.search(f) and classify(f)[0] in (BG, UNK)})
_hit = sorted({f for f in readable if classify(f)[0] not in (BG, UNK)})
print(f"\nđối chiếu chú giải:")
print(f"  họ có tên đọc được khớp quy tắc AMR      {len(_hit):>8,}")
print(f"  họ có TỪ KHOÁ AMR nhưng quy tắc bỏ sót   {len(_missed):>8,}")
if _missed:
    print("  ví dụ bị bỏ sót:", ", ".join(_missed[:10]))
    print("  → Nếu danh sách này toàn tên lạ thì quy tắc cần bổ sung. Nếu nó")
    print("    rỗng mà kênh 'presence' vẫn ít, thì gene thu nạp KHÔNG có tên")
    print("    trong chú giải, và không quy tắc nào cứu được.")
_n_presence = sum(1 for c in cds if cds_evidence.get(c) == "presence")
if _n_presence < 0.001 * len(cds):
    print(f"\n  ! CHỈ {_n_presence:,} phần tử kiểu 'presence' (gene thu nạp).")
    print("    Với cohort này thì quá ít. Prokka/Panaroo đặt tên tốt cho gene")
    print("    nhiễm sắc thể nhưng kém cho gene plasmid. Chạy AMRFinderPlus")
    print("    hoặc abricate trên trình tự đại diện của từng họ — chỉ cần")
    print("    ~16.500 trình tự, vài phút — rồi ghép tên vào `fam_of`.")
    print("    Đây là việc có tỉ lệ lợi ích/công sức cao nhất còn lại.")

# ── top-k dùng chung để cân bằng kênh (xem chú thích bản trước) ─────────────
_deg = collections.Counter()
for s, c, _ in sample_cds:
    _deg[(s, cds_channel.get(c, UNK))] += 1
_med = {}
print("\nbậc mẫu theo kênh (trung vị):")
for ch in CHANNELS:
    d = [v for (s, c), v in _deg.items() if c == ch]
    if d:
        _med[ch] = int(np.median(d))
        print(f"  {ch:<20}{_med[ch]:>8,}")

# k NHỎ ĐỀU vô tình làm một việc đúng: cân bằng kênh. Mỗi kênh góp tối đa k
# phần tử, nên kênh 10,9 triệu cạnh và kênh 18 nghìn cạnh vào z ở cùng thang.
# (k không tiết kiệm bộ nhớ: `ev` vẫn tính cho toàn bộ cạnh rồi mới bị mask.)
# ── CÔNG TẮC ĐỐI CHỨNG: MỘT KÊNH DUY NHẤT ────────────────────────────────
# Bài claim rằng phân rã quan hệ carriage thành kênh cơ chế là thứ tạo ra
# khác biệt. Arm này là đối chứng cho chính claim đó: gộp mọi kênh cơ chế
# thành MỘT quan hệ, giữ nguyên tất cả những thứ khác — nút giả, lọc, chú
# giải, siêu tham số. Con số 8.4% hợp lý cơ chế từng được nhắc trong bài đến
# từ một lần chạy duy nhất của cấu hình cũ; arm này thay nó bằng 5 seed.
#
#   "mechanism"  chín kênh theo bản thể CARD          (mặc định)
#   "single"     một kênh 'inactivation' cho mọi yếu tố kháng; nền giữ nguyên
CHANNEL_MODE = _A.channel_mode
if CHANNEL_MODE not in ("mechanism", "single"):
    raise ValueError("CHANNEL_MODE phải là 'mechanism' hoặc 'single'")

TOPK = 64
N_LIVE_CHANNELS = sum(1 for c in CHANNELS if dist.get(c, 0) > 0)
_big = [c for c, m in _med.items() if m > TOPK]
print(f"\nsố kênh sống: {N_LIVE_CHANNELS} · topk_per_channel = {TOPK} (DÙNG CHUNG)")
print(f"  kênh bị cắt: {_big if _big else 'không có'}")
del _deg, _med, _big

# ── CÔNG TẮC THÍ NGHIỆM ĐỐI CHỨNG ──────────────────────────────────────────
# Lần chạy vừa rồi: 'background' + 'unknown' chiếm 10.362.267 / 10.399.098
# cạnh bằng chứng = 99,6%, và chiếm 84% đóng góp trung bình vào z. Tổng bằng
# chứng cộng dồn trên ~6.400 gene nền mỗi mẫu KHÔNG phải cơ chế — nó là "bộ gen
# này trông giống chủng nào", tức dòng phát sinh loài ở độ phân giải cao.
#
# Không có cách nào đọc ra từ MỘT lần chạy xem bao nhiêu hiệu năng đến từ cơ
# chế và bao nhiêu từ dòng. Phải chạy hai lần và so:
#
#   DROP_BACKGROUND = False   mô hình đầy đủ (như hiện tại)
#   DROP_BACKGROUND = True    CHỈ dùng kênh cơ chế; gene nền vẫn nằm trong đồ
#                             thị cho encoder học biểu diễn, nhưng không được
#                             gửi bằng chứng sang sample
#
# Hiệu số bal-acc giữa hai lần chính là phần hiệu năng đến từ so khớp dòng.
# Nếu bản 'True' vẫn khá (≥ đường cơ sở C) thì cơ chế thật sự có tín hiệu và
# bảng xếp hạng gene đáng tin. Nếu nó sập về mức đường cơ sở A thì tất cả nằm
# ở nền, và mọi diễn giải nhân quả phải rút lại.

# ── v2: ẢNH CHỤP NÀY KHÔNG CÒN LÀ NGUỒN CỦA NÚT ::absent ─────────────────
# Nó chụp SAU bộ lọc 4c2, nên "không mang" ở đây gồm cả mẫu chỉ mang allele đã
# bị lọc. Nút ::absent giờ lấy từ `fam_carriers_raw` (cell 4c2). Biến này chỉ
# còn dùng cho ABSENT_CARRIERS="filtered" (tái lập số cũ) và cho cột đối chiếu
# n_absent_postfilter của bảng t3b.
# ── CHỤP ẢNH "AI MANG HỌ NÀO" TRƯỚC KHI XOÁ CẠNH ──────────────────────────
# BẮT BUỘC phải làm ở đây, trước DROP_BACKGROUND. Nút F::absent cần biết mẫu
# nào KHÔNG mang một họ gene — mà muốn biết "không mang" thì phải biết "ai
# mang", và thông tin đó nằm trong chính những cạnh sắp bị xoá.
# Không chụp trước thì với DROP_BACKGROUND=True, cell 4d2 thấy 'không ai mang
# ompF cả' → miss = 100% mẫu → bỏ qua → 0 nút F::absent, IM LẶNG.
# Đó đúng là chuyện đã xảy ra ở lần chạy 8 (F::absent 8 → 0).
fam_carriers = collections.defaultdict(set)
for _s, _c, _w in sample_cds:
    if (_f := fam_of.get(_c)) is not None:
        fam_carriers[_f].add(_s)

# ── CHỤP MA TRẬN CÓ-MẶT ĐẦY ĐỦ TRƯỚC KHI XOÁ CẠNH ─────────────────────────
# Đường cơ sở C (kNN theo bộ gen phụ) là ĐỐI CHỨNG DÒNG PHÁT SINH LOÀI: nó phải
# dùng TOÀN BỘ bộ gen phụ, không dùng cơ chế. Nếu để nó tự dựng ma trận từ
# `data` sau khi DROP_BACKGROUND đã cắt 99,9% cạnh thì nó biến thành kNN trên
# hồ sơ GENE KHÁNG THUỐC — đối chứng hoàn toàn khác và mạnh hơn hẳn.
# Đo được: 0.681 (đúng) so với 0.782 (đã nhiễm); Jaccard 0.526 so với 0.852.
# v2: ảnh chụp này nằm SAU bộ lọc 4c2 — C/D2 thấy đúng tập allele mô hình thấy.
# Với CORE_FAMILY_FILTER=False chúng thấy cả allele gen lõi (≈ cgMLST), tức một
# đường cơ sở dòng MẠNH hơn; đọc biên của nhánh đó theo đúng nghĩa này.
_si = {s_: i for i, s_ in enumerate(samples)}
_ci = {c_: i for i, c_ in enumerate(cds)}
_pair = [(_si[s_], _ci[c_]) for s_, c_, _w in sample_cds
         if s_ in _si and c_ in _ci]
full_presence = (
    np.fromiter((a for a, b in _pair), dtype=np.int32, count=len(_pair)),
    np.fromiter((b for a, b in _pair), dtype=np.int32, count=len(_pair)),
    len(samples), len(cds))
print(f"\nchụp bộ gen phụ đầy đủ cho đường cơ sở C: {len(_pair):,} cạnh")
del _si, _ci, _pair

DROP_BACKGROUND = False

if DROP_BACKGROUND:
    _n0 = len(sample_cds)
    _drop = {c for c in cds if cds_channel.get(c) in ("background", "unknown")}
    sample_cds = [(s, c, w) for s, c, w in sample_cds if c not in _drop]
    print(f"\n[ĐỐI CHỨNG] bỏ bằng chứng của {len(_drop):,} phần tử nền/chưa biết")
    print(f"  cạnh bằng chứng {_n0:,} → {len(sample_cds):,} "
          f"({len(sample_cds)/max(_n0,1):.1%})")
    print("  (các phần tử đó VẪN ở trong đồ thị cho encoder — chỉ mất quyền")
    print("   gửi bằng chứng thẳng sang sample)")
    del _n0, _drop

# ----------------------------------------------------------------------
# Cell 4d2 — ALLELE GIẢ: ĐƯA BẰNG CHỨNG VỀ ĐÚNG CHỖ   (MỚI)
#
# Cell 4d vừa cho biết mỗi yếu tố kháng thuốc có KIỂU BẰNG CHỨNG khác nhau.
# Cell này thi hành điều đó. Không có nó thì trục 'kiểu bằng chứng' chỉ là
# thông tin trang trí, và trục đột biến — thứ anh nhắm tới từ đầu — vẫn trơ.
#
# Vấn đề cụ thể, bằng số của chính lần chạy trước:
#   · kênh target = 0.000 ở 8/12 thuốc dù có 257 cds và 18.363 cạnh
#   · lý do: gyrA/parC/rpoB là gene LÕI, có ở ~100% mẫu. "Mẫu này có gyrA" là
#     bằng chứng bằng 0 vì mọi mẫu đều có. Bằng chứng nằm ở ĐỘT BIẾN.
#   · nhưng đột biến chỉ là nút encoder: nó sửa embedding của cds rồi thôi,
#     không bao giờ tự gửi bằng chứng sang sample. Với 960 mẫu huấn luyện,
#     đường gián tiếp đó quá yếu để học được gì.
#
# Cách sửa KHÔNG cần đụng vào model: tạo NÚT GIẢ trong danh sách `cds`.
#   POINT::<đột biến>   một nút cho MỖI ĐỘT BIẾN trong danh mục curate của
#                       AMRFinder — nối tới mọi mẫu mang bất kỳ allele nào có
#                       đột biến đó. Đặc trưng = trung bình vector các allele
#                       mang nó, tức "chữ ký allele của đột biến này". Đây
#                       chính là giả thuyết đột biến→allele: mọi allele mang
#                       gyrA_S83L dùng CHUNG một nút, nên sức mạnh thống kê
#                       được gộp lại thay vì tán ra 47 allele riêng lẻ.
#   <gene>::absent      cho gene kiểu 'absence' — nối tới mẫu KHÔNG mang CDS nào
#                       của gene đó trong đồ thị CHƯA lọc (v2). Biến MẤT GENE
#                       thành một sự CÓ MẶT, để phép gộp đơn điệu không âm nhìn
#                       thấy được (ompF/ompC, nfsA/nfsB).
# Cùng lúc, allele gốc của các họ 'mutation'/'intrinsic' bị chuyển sang kênh
# 'background': chúng vẫn ở trong đồ thị cho encoder dùng, nhưng thôi giả vờ
# rằng sự có mặt của chúng là bằng chứng cơ chế.

ABS_MODES = {"absence"}

fam_cds = collections.defaultdict(list)
for c in cds:
    f = fam_of.get(c)
    if f:
        fam_cds[f].append(c)
cds_ix = {c: i for i, c in enumerate(cds)}
smp_of_cds = collections.defaultdict(set)
for s, c, _ in sample_cds:
    smp_of_cds[c].add(s)
muts_of_cds = collections.defaultdict(list)
for c, m in cds_mutation:
    muts_of_cds[c].append(m)

new_ids, new_rows, new_edges = [], [], []
n_mutnode = n_absnode = 0

# ── 1. nút giả cho ĐỘT BIẾN — DÙNG DANH MỤC CURATE CỦA AMRFinder ──────────
# Trước đây tôi suy đoán đột biến nào "đáng kể" theo độ phổ biến (5-25% mẫu).
# Đó là phỏng đoán. AMRFinder cho thẳng danh mục đã curate: mỗi dòng POINT nói
# rõ allele nào mang đột biến kháng thuốc nào (gyrA_S83L, parC_E84V, ftsI_
# N337NYRIN...). Gộp theo KÝ HIỆU ĐỘT BIẾN, không theo allele: mọi allele mang
# gyrA_S83L cùng trỏ vào một nút. Đó chính là giả thuyết đột biến→allele —
# sức mạnh thống kê được chia sẻ giữa các allele mang cùng đột biến.
# ── HỢP NHẤT ĐỘT BIẾN AMRFinder VÀO TẬP CỦA DATASET ───────────────────────
# Hai vũ trụ song song cho cùng một sự kiện sinh học:
#     dataset  : groups_04471-M-S83L   (1,1 triệu nút, nối cds qua graph)
#     AMRFinder: gyrA_S83L             (52 ký hiệu trên 141 allele)
# Khoá nối KHÔNG phải tên gene mà là **cds seqhash** — cả hai bên đều gắn vào
# đó, và 457/457 allele AMRFinder đã khớp với cds trong đồ thị. Trên cùng một
# cds, so thay thế của hai bên.
#
# Phải DÒ ĐỘ LỆCH TOẠ ĐỘ, không được giả định bằng 0: peptide tín hiệu bị cắt
# hay gốc Met đầu chuỗi làm dataset đánh số lệch AMRFinder vài đơn vị, và khi
# đó mọi phép nối theo vị trí sai IM LẶNG (đo trên dữ liệu cấy lỗi: lệch +1 →
# khớp 0/54; có bù → 54/54).
#
# Thu được: TẬP DƯƠNG CÓ NHÃN trong 1,1 triệu đột biến. Đó là thứ mở khoá cho
# (a) đo chất lượng vector đột biến bằng âm tính THẬT, và (b) mở rộng danh mục
# sang các đột biến AMRFinder chưa biết.
# parse_mut() dựng ở cell 4c2 — KHÔNG giả định dấu phân cách. Bản cũ ở đây
# tách bằng `.split("-M-")[-1]` và nối được 0/171 cặp trên dữ liệu thật mà
# không ai biết vì sao; hai nguyên nhân khác hẳn nhau bị gộp vào một dòng in.
_ds_sub = collections.defaultdict(dict)
_n_mut_of_cds = collections.Counter()
for _c, _m in cds_mutation:
    _n_mut_of_cds[_c] += 1
    _g, _a, _p, _b = parse_mut(_m)
    if _p is not None:
        _ds_sub[_c][(_a, _p, _b)] = _m

def _amr_sub(sym):
    _g, _a, _p, _b = parse_mut(sym)
    return (_a, _p, _b) if _p is not None else None

_votes = collections.Counter()
for _c, _syms in point_of_cds.items():
    for _s in _syms:
        _k = _amr_sub(_s)
        if _k and _ds_sub.get(_c):
            for _d in range(-5, 6):
                if (_k[0], _k[1] + _d, _k[2]) in _ds_sub[_c]:
                    _votes[_d] += 1
OFFSET = _votes.most_common(1)[0][0] if _votes else 0

amr_label = {}                       # id đột biến dataset → ký hiệu AMRFinder
_n_amr = _n_nonode = _n_notfound = _n_indel = _n_unparsed = 0
for _c, _syms in point_of_cds.items():
    for _s in _syms:
        _k = _amr_sub(_s)
        if _k is None:
            _n_indel += 1
            continue
        _n_amr += 1
        _idx = _ds_sub.get(_c)
        if not _idx:
            if _n_mut_of_cds.get(_c, 0):
                _n_unparsed += 1      # CÓ nút đột biến, nhưng không đọc được id
            else:
                _n_nonode += 1        # thật sự không có nút đột biến nào
        elif (_k[0], _k[1] + OFFSET, _k[2]) in _idx:
            amr_label[_idx[(_k[0], _k[1] + OFFSET, _k[2])]] = _s
        else:
            _n_notfound += 1

print(f"\nhợp nhất AMRFinder ↔ đột biến dataset (độ lệch toạ độ {OFFSET:+d}):")
print(f"  nối được {_n_amr - _n_nonode - _n_notfound - _n_unparsed:,}/{_n_amr:,} cặp "
      f"→ {len(amr_label):,} nút đột biến được gắn nhãn "
      f"({len(set(amr_label.values()))} ký hiệu)")
if _n_nonode:
    print(f"  {_n_nonode:,} cặp: cds có cờ nhưng không có nút đột biến nào "
          f"(allele trùng trình tự tham chiếu) — vẫn cần nút POINT:: riêng")
if _n_unparsed:
    print(f"  {_n_unparsed:,} cặp: cds CÓ nút đột biến nhưng KHÔNG đọc được id")
    print("    → đây là lỗi định dạng, không phải sinh học. Xem khối CHẨN ĐOÁN")
    print("      ĐỊNH DẠNG ID ĐỘT BIẾN ở cell 4c2 và sửa parse_mut().")
if _n_notfound:
    print(f"  {_n_notfound:,} cặp: có nút đột biến nhưng không thay thế nào trùng")
if _n_indel:
    print(f"  {_n_indel:,} ký hiệu chèn/xoá — nối theo vị trí không áp dụng được")
if OFFSET != 0:
    print(f"  ! TOẠ ĐỘ LỆCH {OFFSET:+d}: dataset và AMRFinder đánh số khác nhau.")
    print(f"    Không bù thì mọi phép nối theo vị trí sai im lặng.")
if _n_amr and (_n_amr - _n_nonode - _n_notfound - _n_unparsed) / _n_amr < 0.5:
    print("  ! Nối được dưới một nửa. Kiểm tra lại quy ước đặt tên đột biến của")
    print("    pipeline gọi biến thể trước khi dùng nhãn này làm tập dương.")
del _ds_sub, _votes

by_sym = collections.defaultdict(list)
for c in cds:
    for sym in point_of_cds.get(c, []):
        by_sym[sym].append(c)

# Ngưỡng RIÊNG, thấp hơn MIN_PREV, cho đột biến đã curate. Lý do: MIN_PREV=5
# đặt ra để loại cds ngẫu nhiên không ước lượng được gì. Một đột biến đã được
# AMRFinder curate thì khác hẳn — nó là bằng chứng nhân quả kể cả ở 3 mẫu.
# Lần chạy trước MIN_PREV=5 nuốt mất 30/52 ký hiệu, trong đó có ompC_R195L
# khiến kênh 'permeability' về 0 cạnh.
# ── CÔNG TẮC D1: ĐỘ MỊN CỦA NÚT BẰNG CHỨNG ────────────────────────────────
# Đây là thí nghiệm D1. Ba nhánh dựng CÙNG một lượng bằng chứng từ CÙNG một
# danh mục AMRFinder; chỉ khác nhau ở chỗ bằng chứng đó nằm trên BAO NHIÊU nút.
#
#   "pooled"      MỘT nút mỗi ký hiệu đột biến; đặc trưng = trung bình các
#                 allele mang nó; nối tới HỢP các mẫu mang bất kỳ allele nào.
#                 ← biểu diễn hiện tại của AmrChannelGNN
#   "pooled_one"  vẫn MỘT nút mỗi ký hiệu, CÙNG tập cạnh, nhưng đặc trưng lấy
#                 của allele phổ biến nhất thay vì trung bình. Nhánh này tồn
#                 tại để tách hai thứ mà "pooled" đổi CÙNG LÚC: gộp CẠNH (chia
#                 sẻ gradient giữa các allele) và làm mượt ĐẶC TRƯNG (lấy trung
#                 bình). Thiếu nó thì có hiệu ứng cũng không nói được cái nào
#                 tạo ra, và người phản biện sẽ hỏi đúng câu đó.
#   "allele"      MỘT nút cho MỖI cặp (ký hiệu, allele); đặc trưng của chính
#                 allele đó; chỉ nối tới mẫu mang CHÍNH allele đó. ← đối chứng,
#                 mô phỏng biểu diễn mức allele.
#
# ĐIỀU KIỆN SO SÁNH ĐƯỢC — chỗ dễ hỏng nhất của cả thí nghiệm: ngưỡng
# MIN_PREV_POINT áp lên SỐ MẪU CỦA KÝ HIỆU, ở cả ba nhánh. Nếu lọc theo từng
# allele thì nhánh 'allele' âm thầm mất các allele hiếm, hai nhánh mang lượng
# thông tin KHÁC NHAU, và mọi chênh lệch đo được sau đó không quy cho độ mịn
# được nữa. parC_S80I trải trên 25 allele mà phần lớn dưới 3 mẫu — lọc theo
# allele sẽ xoá gần hết chúng và biến D1 thành một phép so vô nghĩa.
POINT_POOLING = _A.point_pooling
if POINT_POOLING not in ("pooled", "pooled_one", "allele"):
    raise ValueError(f"POINT_POOLING={POINT_POOLING!r} không hợp lệ. Chọn: "
                     "pooled / pooled_one / allele")

MIN_PREV_POINT = 3
point_group = {}          # id nút giả → ký hiệu đột biến; cell 4g đo theo cái này
_wp = np.zeros(0)         # trọng số cạnh nút giả; khối kiểm toán ghi đè

def _emit_point(pid, feat_ix, smps, sym, ch0, dc0, fam0, cn=None):
    """cn: copy_number đã quy đổi cho từng mẫu. None = 1 cho mọi mẫu.

    ĐÂY LÀ CHỖ DỄ LÀM HỎNG D1 NHẤT. Nếu nhánh gộp cứ để copy_number = 1 thì
    một mẫu mang HAI allele cùng ký hiệu chỉ đóng góp một cạnh trọng số 1,
    trong khi nhánh 'allele' cho nó hai cạnh — nhánh allele được nhiều bằng
    chứng hơn, và chênh lệch đo được sau đó quy cho 'nhiều dữ liệu hơn' chứ
    không quy cho độ mịn. Trên fixture, bỏ qua chỗ này làm cạnh chênh 665 so
    với 906, tức 36%.

    Mô hình tính bằng chứng bằng softplus(x·u) · log2(1 + copy_number) rồi
    CỘNG. Nên để một cạnh gộp mang đúng lượng của k cạnh allele, đặt
    copy_number = 2^k − 1: khi đó log2(1 + cn) = k, bằng đúng tổng của k cạnh
    trọng số 1. Không phải mẹo — đó là phép quy đổi DUY NHẤT giữ tổng bằng
    chứng bất biến dưới hàm mà mô hình đang dùng, và khối KIỂM TOÁN ở dưới in
    ra hai tổng đó để chứng minh chúng bằng nhau chứ không phải giả định.
    """
    new_ids.append(pid)
    new_rows.append(cds_feat[feat_ix].mean(0) if len(feat_ix) > 1
                    else cds_feat[feat_ix[0]])
    new_edges.extend((s, pid, float(cn[s]) if cn is not None else 1.0)
                     for s in smps)
    cds_channel[pid], cds_evidence[pid] = ch0, "mutation"
    cds_drugclass[pid] = dc0
    cds_amrname[pid] = sym
    fam_of[pid] = fam0
    point_group[pid] = sym

_skipped, _n_sym_kept, _n_allele_rare, _n_dup_edge = [], 0, 0, 0
for sym, cl in sorted(by_sym.items()):
    smps = set().union(*(smp_of_cds[c] for c in cl)) if cl else set()
    if len(smps) < MIN_PREV_POINT:
        _skipped.append((sym, len(smps)))
        continue                        # quá hiếm để ước lượng được gì
    _n_sym_kept += 1
    ch0, _e0, dc0, _n0 = amr_of_cds.get(cl[0], ("target_alteration", "", set(), ""))
    _fam0 = fam_of.get(cl[0], sym.split("_")[0])
    _cn = collections.Counter()
    for _c in cl:
        for _s in smp_of_cds[_c]:
            _cn[_s] += 1
    # 2^k − 1 để log2(1+cn) = k. Chặn k ở 20 cho an toàn số học; k thật là 1–3
    # (một mẫu có một bản sao gene lõi), k lớn là dấu hiệu chú giải có vấn đề.
    if max(_cn.values(), default=0) > 20:
        print(f"  ! {sym}: có mẫu mang {max(_cn.values())} allele cùng ký hiệu "
              "— chặn ở 20, kiểm tra lại chú giải")
    _cnw = {_s: float(2 ** min(_k, 20) - 1) for _s, _k in _cn.items()}
    if POINT_POOLING == "allele":
        for c in sorted(cl):
            _my = smp_of_cds[c]
            if not _my:
                continue                # allele không mẫu nào mang: không có cạnh
            if len(_my) < MIN_PREV_POINT:
                _n_allele_rare += 1
            _emit_point(f"POINT::{sym}@{c}", [cds_ix[c]], _my,
                        sym, ch0, dc0, _fam0)
            n_mutnode += 1
        _n_dup_edge += sum(len(smp_of_cds[c]) for c in cl) - len(smps)
    elif POINT_POOLING == "pooled_one":
        _big = max(cl, key=lambda c: (len(smp_of_cds[c]), c))
        _emit_point(f"POINT::{sym}", [cds_ix[_big]], smps,
                    sym, ch0, dc0, _fam0, _cnw)
        n_mutnode += 1
    else:
        _emit_point(f"POINT::{sym}", [cds_ix[c] for c in cl], smps,
                    sym, ch0, dc0, _fam0, _cnw)
        n_mutnode += 1

if by_sym:
    print(f"đột biến curate: {len(by_sym)} ký hiệu trên "
          f"{sum(len(v) for v in by_sym.values())} allele")
    if _skipped:
        print(f"  bỏ {len(_skipped)} ký hiệu có dưới {MIN_PREV_POINT} mẫu: "
              + ", ".join(f"{k}({n})" for k, n in _skipped[:10]))
    _top = sorted(by_sym.items(), key=lambda kv: -len(kv[1]))[:8]
    print("  nhiều allele nhất:", ", ".join(f"{k}({len(v)})" for k, v in _top))
    print(f"  POINT_POOLING = {POINT_POOLING!r}: {_n_sym_kept} ký hiệu giữ lại "
          f"-> {n_mutnode:,} nút bằng chứng")
    if POINT_POOLING == "allele":
        print(f"    {_n_allele_rare:,} nút có dưới {MIN_PREV_POINT} mẫu — GIỮ LẠI "
              "có chủ ý: lọc chúng đi thì hai nhánh không còn cùng thông tin")
        print(f"    độ phân mảnh trung bình: {n_mutnode / max(_n_sym_kept, 1):.1f} "
              "nút mỗi ký hiệu")
    # ── KIỂM TOÁN LƯỢNG BẰNG CHỨNG ────────────────────────────────────────
    # Hai nhánh PHẢI mang CÙNG một lượng bằng chứng, nếu không thì chênh lệch
    # đo được quy cho 'nhiều dữ liệu hơn' chứ không quy cho độ mịn. Mô hình
    # dùng log2(1+copy_number) rồi CỘNG, nên đại lượng cần so là Σlog2(1+cn),
    # KHÔNG phải số cạnh — số cạnh khác nhau chính là thứ đang thí nghiệm.
    # SO CON SỐ NÀY GIỮA HAI NHÁNH TRƯỚC KHI ĐỌC BẤT KỲ KẾT QUẢ NÀO. Nó phải
    # trùng tới chữ số lẻ; lệch là lỗi ở cell này chứ không phải phát hiện.
    _wp = np.array([w for s, c, w in new_edges if c in point_group], dtype=float)
    if _wp.size:
        print(f"    kiểm toán bằng chứng: {_wp.size:,} cạnh · "
              f"Σlog2(1+cn) = {np.log2(1.0 + _wp).sum():,.1f}"
              "   <- phải BẰNG NHAU ở cả ba nhánh")
        if (_wp > 1).any():
            print(f"    ({int((_wp > 1).sum()):,} mẫu mang từ 2 allele trở lên "
                  "của cùng ký hiệu; copy_number đã quy đổi thành 2^k − 1)")

# ── 2. nút giả cho MẤT GENE trên gene kiểu 'absence' ───────────────────────
# v2 — SỬA LỖI ::absent. Bản cũ lấy tập mang từ `fam_carriers`, chụp ở cell 4d,
# tức SAU bộ lọc 4c2. Nên "mẫu không mang F" thực ra là "mẫu không mang allele
# nào CÒN SỐNG SAU LỌC của F": mẫu chỉ mang một allele hiếm (< MIN_PREV mẫu)
# hay một allele của họ lõi bị bỏ đều bị đếm là MẤT gene. Trên dữ liệu thật
# 60–85% isolate "mất" ompC/ompF — gene porin gần như phổ quát — và số nút phụ
# thuộc bộ lọc: 14 họ/8 nút ở đồ thị cũ, 8 họ/2 nút ở đồ thị mới, cùng bộ gen.
#
# Bản này:
#   1. tập mang lấy từ `fam_carriers_raw`, chụp ở cell 4c2 TRƯỚC mọi bộ lọc;
#   2. gộp theo GENE, không theo cụm: ompF bị tách thành `ompF` và `ompF_2`
#      thì mẫu mang ompF_2 KHÔNG mất ompF. Khoá gene = tên cụm bỏ tiền tố
#      `groups_` và đuôi `_<số>`; tên ghép kiểu `a~~~b` tính cho CẢ HAI gene
#      (thận trọng: thà đếm thừa người mang còn hơn đếm thừa người mất);
#   3. gene nào là kiểu 'absence' do QUY TẮC trên tên gene quyết định, không do
#      allele đầu tiên còn sống (allele đó có thể là allele AMRFinder kiểu
#      'mutation', và cả họ bị bỏ sót);
#   4. đặc trưng = trung bình vector đại diện các cụm của gene, lấy trước khi
#      4c2 tỉa họ — cũng không phụ thuộc bộ lọc.
# Kiểm chứng được: nút ::absent GIỐNG HỆT NHAU dù MIN_PREV, bộ lọc lõi hay
# DROP_BACKGROUND thế nào. Bảng t3b_absent_nodes ghi từng gene để đối chiếu.
#
# GIỚI HẠN — phải nói trong bài: "mất" = không có CDS nào của gene được gọi và
# xếp vào cụm mang tên gene đó. Gene bị gián đoạn mà vẫn gọi được CDS (dịch
# khung, IS chèn giữa) vẫn tính là CÓ. Allele phân kì bị xếp vào cụm KHÔNG tên
# (groups_XXXX) thì mẫu đó bị tính là MẤT — khối chẩn đoán dưới đây dò trường
# hợp này bằng cosine vector, và KHÔNG tự gộp: ompC/ompF/phoE là họ hàng xa của
# nhau, gộp theo ngưỡng cosine có thể nhập nhầm chúng.
all_s = set(samples)
n_abs_skip = 0
_abs_rows = []
_GENE_PREFIX = re.compile(r"^(groups?|porin|gene|cds)_", re.I)
_GENE_SUFFIX = re.compile(r"(_\d+)+$")

def _gene_keys(fam):
    """tên cụm -> {khoá gene (chữ thường): nhãn hiển thị}. Cụm id thuần -> {}."""
    out = {}
    for part in str(fam).split("~~~"):
        lab = _GENE_SUFFIX.sub("", _GENE_PREFIX.sub("", part.strip()))
        if lab and not _ID_ONLY.match(lab.lower()):
            out.setdefault(lab.lower(), lab)
    return out

def _carriers_of(fams, src):
    out = set()
    for f in fams:
        out |= src.get(f, set())
    return out & all_s

def _abs_drugs(dc):
    return {d for d, cl in DRUG_CLASS.items() if cl & dc}

if ABSENT_CARRIERS == "raw":
    _clusters_of_gene = collections.defaultdict(set)
    for f in families_raw:
        for k in _gene_keys(f):
            _clusters_of_gene[k].add(f)
    _rule_of_gene = {k: classify(k) for k in _clusters_of_gene}
    abs_fams = sorted(k for k, r in _rule_of_gene.items() if r[1] in ABS_MODES)
    _frow = {f: i for i, f in enumerate(families_raw)}
    _unnamed = np.array([not _gene_keys(f) for f in families_raw])
    _fam_n = np.array([len(fam_carriers_raw.get(f, ())) for f in families_raw])
    for k in abs_fams:
        ch_k, _ev, dc_k = _rule_of_gene[k]
        cl = sorted(_clusters_of_gene[k],
                    key=lambda f: (-len(fam_carriers_raw.get(f, ())), f))
        have = _carriers_of(cl, fam_carriers_raw)
        miss = all_s - have
        have_pf = _carriers_of(cl, fam_carriers)          # đối chiếu: cách cũ
        lab = _gene_keys(cl[0])[k]
        pid = f"{lab}::absent"
        feat = family_feat_raw[[_frow[f] for f in cl]].mean(0)
        # chẩn đoán: cụm KHÔNG TÊN nào giống gene này nhất, và nó phủ bao nhiêu
        # mẫu đang bị tính là "mất"?
        _v = feat / max(float(np.linalg.norm(feat)), 1e-12)
        _cos = family_feat_raw @ _v
        _cos[~(_unnamed & (_fam_n > 0))] = -np.inf
        _fin = _cos[np.isfinite(_cos)]
        _j = int(np.argmax(_cos)) if _fin.size else -1
        _nf = families_raw[_j] if _j >= 0 else ""
        _ncos = float(_cos[_j]) if _j >= 0 else float("nan")
        _ncov = len(miss & fam_carriers_raw.get(_nf, set())) if _nf else 0
        # ngưỡng "giống bất thường": ≥ 0,2 VÀ vượt nền 6 độ lệch chuẩn. Ở dữ
        # liệu thật cosine giữa hai CDS ngẫu nhiên ~0,001–0,003 (bảng t15).
        _thr = (max(0.2, float(_fin.mean() + 6 * _fin.std())) if _fin.size
                else float("inf"))
        row = {"gene": lab, "clusters": "|".join(cl), "n_clusters": len(cl),
               "channel": ch_k, "drugs": "|".join(sorted(_abs_drugs(dc_k))),
               "n_samples": len(all_s), "n_carriers": len(have),
               "n_absent": len(miss), "frac_absent": _r4(len(miss) / len(all_s)),
               "n_absent_postfilter": len(all_s - have_pf),
               "nearest_unnamed_cluster": _nf, "nearest_cos": _r4(_ncos),
               "nearest_cos_threshold": _r4(_thr),
               "nearest_covers_absent": _ncov,
               "nearest_flag": int(bool(_ncov) and _ncos >= _thr)}
        if len(miss) < MIN_PREV or len(miss) > 0.95 * len(all_s):
            n_abs_skip += 1
            row.update(built=0, reason=("< MIN_PREV mẫu mất gene"
                                        if len(miss) < MIN_PREV else
                                        "> 95% mẫu mất gene"))
            _abs_rows.append(row)
            continue
        row.update(built=1, reason="", node_id=pid)
        _abs_rows.append(row)
        new_ids.append(pid)
        new_rows.append(feat)
        new_edges += [(s, pid, 1.0) for s in sorted(miss)]
        cds_channel[pid] = ch_k
        cds_evidence[pid] = "absence"
        cds_drugclass[pid] = _abs_drugs(dc_k)
        fam_of[pid] = cl[0]
        n_absnode += 1

    print(f"\nnút ::absent (v2, tập mang tính trên đồ thị CHƯA lọc, gộp theo gene):")
    print(f"  {'gene':<8}{'cụm':>4}{'mang':>7}{'mất':>6}{'% mất':>7}"
          f"{'mất nếu tính sau lọc':>22}   dựng?")
    for r in _abs_rows:
        print(f"  {r['gene']:<8}{r['n_clusters']:>4}{r['n_carriers']:>7,}"
              f"{r['n_absent']:>6,}{r['frac_absent']:>7.1%}"
              f"{r['n_absent_postfilter']:>22,}   "
              + ("có" if r["built"] else "không — " + r["reason"]))
    for r in _abs_rows:
        if r["n_clusters"] > 1:
            print(f"  {r['gene']}: gộp {r['n_clusters']} cụm — {r['clusters']}")
        if r["built"] and r["frac_absent"] > 0.20:
            print(f"  ! {r['gene']}: {r['frac_absent']:.0%} mẫu 'mất' một gene gần như "
                  "phổ quát ở E. coli — kiểm tra cột nearest_* trong t3b")
        if r["nearest_flag"]:
            print(f"  ? {r['gene']}: cụm không tên {r['nearest_unnamed_cluster']} "
                  f"(cosine {r['nearest_cos']:.2f}) có mặt ở "
                  f"{r['nearest_covers_absent']} mẫu đang tính là mất — có thể là "
                  "allele phân kì của cùng gene")
    del _clusters_of_gene, _rule_of_gene, _frow, _unnamed, _fam_n
else:
    # ── HÀNH VI CŨ, giữ nguyên từng dòng — CHỈ để tái lập số cũ ─────────────
    abs_fams = {f for f, cl in fam_cds.items()
                if cl and cds_evidence.get(cl[0]) in ABS_MODES}
    for f in sorted(abs_fams):
        have = fam_carriers.get(f, set())
        miss = all_s - have
        _row = {"gene": f, "clusters": f, "n_clusters": 1,
                "n_samples": len(all_s), "n_carriers": len(have & all_s),
                "n_absent": len(miss), "frac_absent": _r4(len(miss) / len(all_s)),
                "n_absent_postfilter": len(miss)}
        if len(miss) < MIN_PREV or len(miss) > 0.95 * len(all_s):
            n_abs_skip += 1
            _abs_rows.append(dict(_row, built=0))
            continue                       # không ai mất, hoặc gần như ai cũng mất
        pid = f"{f}::absent"
        new_ids.append(pid)
        new_rows.append(cds_feat[[cds_ix[c] for c in fam_cds[f]]].mean(0))
        new_edges += [(s, pid, 1.0) for s in miss]
        c0 = fam_cds[f][0]
        cds_channel[pid] = cds_channel_hint.get(c0) or cds_channel.get(c0, "absence")
        cds_evidence[pid] = "absence"
        cds_drugclass[pid] = cds_drugclass.get(c0, set())
        fam_of[pid] = f
        n_absnode += 1
        _abs_rows.append(dict(_row, built=1, node_id=pid,
                              channel=cds_channel[pid],
                              drugs="|".join(sorted(cds_drugclass[pid]))))
    print(f"\n! ABSENT_CARRIERS='filtered': hành vi CŨ (tập mang tính SAU bộ lọc).")
    print("  Chỉ dùng để tái lập số cũ. Không dùng cho kết quả của bài.")
emit_csv("t3b_absent_nodes", _abs_rows, tagged=True)

# ── 3. allele gốc của họ 'mutation'/'intrinsic' → background ───────────────
# Chúng có ở mọi mẫu nên sự CÓ MẶT không phân biệt được gì; giữ chúng trong
# kênh cơ chế chỉ làm kênh đó thành cột hằng số.
n_demote = 0
for c in cds:
    if cds_evidence.get(c) in ("mutation", "intrinsic")             and cds_channel.get(c) not in ("background", "unknown"):
        cds_channel[c] = "background"
        n_demote += 1

# ── CỘNG TUYẾN GIỮA CÁC NÚT ĐỘT BIẾN ──────────────────────────────────────
# Lần trước gyrA_S83L và gyrA_D87N ra bằng chứng BẰNG NHAU tới 4 chữ số thập
# phân (17,3439) và cùng 319 mẫu — dấu hiệu chúng có TẬP MẪU GIỐNG HỆT nhau.
# Khi đó mô hình không thể tách đóng góp của chúng, và việc xếp hạng riêng lẻ
# hai đột biến này là vô nghĩa: chúng phải được đọc như MỘT khối.
# Gộp theo KÝ HIỆU, không theo nút. Hai lý do: (a) bản cũ quét lại toàn bộ
# new_edges một lần cho MỖI nút — chịu được với 22 nút, không chịu được với
# vài trăm nút của nhánh 'allele'; (b) chẩn đoán cộng tuyến phải cho ra CÙNG
# một bảng ở cả ba nhánh, nếu không thì không đọc chéo được.
_sets = collections.defaultdict(set)
for _s, _c, _ in new_edges:
    _sym = point_group.get(_c)
    if _sym:
        _sets[_sym].add(_s)
_sets = dict(_sets)
_pairs = []
_pl = sorted(_sets)
for _i in range(len(_pl)):
    for _j in range(_i + 1, len(_pl)):
        a, b = _sets[_pl[_i]], _sets[_pl[_j]]
        if not a or not b:
            continue
        inter = len(a & b)
        jac = inter / len(a | b)
        ovl = inter / min(len(a), len(b))     # hệ số BAO HÀM
        if jac > 0.95:
            _pairs.append(("≡", _pl[_i], _pl[_j], jac, ovl))
        elif ovl > 0.90 and min(len(a), len(b)) / max(len(a), len(b)) > 0.5:
            # ĐÒI THÊM KÍCH THƯỚC SO SÁNH ĐƯỢC. Lần chạy trước tôi chỉ đặt
            # ovl > 0.90 và nó báo 37 cặp, phần lớn vô nghĩa:
            #     acrR_R45C ⊂ gyrA_S83L   (Jaccard 0.011, bao hàm 1.000)
            # Một đột biến ở 2 mẫu nằm gọn trong một đột biến ở 300 mẫu KHÔNG
            # phải bài toán cộng tuyến đối xứng: gyrA vẫn được 298 mẫu còn lại
            # định danh tốt. Chỉ khi hai tập XẤP XỈ BẰNG NHAU và lồng nhau thì
            # cả hai mới không tách được — như gyrA_D87N ⊂ parC_S80I.
            sm, bg = ((_pl[_i], _pl[_j]) if len(a) < len(b)
                      else (_pl[_j], _pl[_i]))
            _pairs.append(("⊂", sm, bg, jac, ovl))
if _pairs:
    # Chỉ so Jaccard là chưa đủ. Trường hợp hay gặp hơn ở QRDR là BAO HÀM chứ
    # không phải trùng nhau: hầu như mọi chủng mang parC_S80I đều đã có
    # gyrA_S83L trước (parC là đột biến thứ cấp, cần gyrA làm nền). Khi đó
    # Jaccard chỉ ~0,89 — lọt ngưỡng 0,95 — nhưng mô hình vẫn có thể bỏ hẳn
    # gyrA và dùng một mình parC, vì parC đã đủ để nhận diện cùng nhóm mẫu.
    # Đó đúng là thứ đã xảy ra: bảng CIP lần trước toàn parC, gyrA biến mất.
    print(f"\n  ! {len(_pairs)} cặp đột biến không tách được về mặt thống kê:")
    for kind, a, b, j, o in _pairs[:10]:
        rel = "trùng tập mẫu" if kind == "≡" else "tập mẫu NẰM TRONG"
        print(f"      {a} {kind} {b}   ({rel}; Jaccard {j:.3f}, bao hàm {o:.3f})")
    print("    Mô hình chỉ giữ MỘT trong mỗi cặp và cho cái kia trọng số ~0 —")
    print("    hành vi bình thường của phạt L1 trên biến cộng tuyến. Bảng xếp")
    print("    hạng vì thế KHÔNG phản ánh tầm quan trọng sinh học: phải đọc")
    print("    mỗi cặp như MỘT khối đồng-xuất-hiện.")

# Allele vừa bị hạ xuống nền vẫn còn cạnh bằng chứng nếu DROP_BACKGROUND đã
# chạy ở cell 4d TRƯỚC lúc hạ. Dọn nốt — chúng bị hạ chính vì sự có mặt của
# chúng không phải bằng chứng, nên để lại cạnh là mâu thuẫn.
if DROP_BACKGROUND and n_demote:
    _dem = {c for c in cds if cds_channel.get(c) in ("background", "unknown")}
    _n1 = len(sample_cds)
    sample_cds = [t for t in sample_cds if t[1] not in _dem]
    if _n1 != len(sample_cds):
        print(f"  dọn thêm {_n1 - len(sample_cds):,} cạnh của allele vừa hạ xuống nền")
    del _dem, _n1

if new_ids:
    cds = cds + new_ids
    cds_feat = np.vstack([cds_feat, np.stack(new_rows)])
    sample_cds = sample_cds + new_edges

print(f"nút giả đã thêm:")
print(f"  POINT::<đột biến>   {n_mutnode:>8,}  (từ danh mục AMRFinder)")
print(f"  <gene>::absent      {n_absnode:>8,}  (gene kiểu absence: {len(abs_fams)}, "
      f"bỏ {n_abs_skip}; ABSENT_CARRIERS={ABSENT_CARRIERS!r})")
print(f"  cạnh mẫu→nút giả    {len(new_edges):>8,}")
print(f"  allele gốc hạ xuống 'background': {n_demote:,}")
print(f"  cds {len(cds)-len(new_ids):,} → {len(cds):,}")

if n_mutnode == 0 and point_of_cds:
    print("\n  ! AMRFinder có dòng POINT nhưng không dựng được nút giả nào —")
    print("    mọi đột biến đều dưới MIN_PREV mẫu. Hạ MIN_PREV ở cell 4c2.")
if n_mutnode == 0 and n_absnode == 0:
    print("\n  ! Không có nút giả nào. Kênh target/absence sẽ tiếp tục ~0 —")
    print("    đúng như lần chạy trước. Nguyên nhân gần như chắc chắn là chú")
    print("    giải: không nhận ra được gyrA/parC/ompF thì không có gì để dựng.")

# ── GỘP KÊNH cho arm đối chứng ───────────────────────────────────────────
# Gộp SAU khi nút giả đã dựng trong kênh thật của chúng: gộp trước thì kênh
# 'absence' không tồn tại để mà gộp, và arm đối chứng sẽ khác arm chính ở HAI
# chỗ thay vì một.
if globals().get("CHANNEL_MODE", "mechanism") == "single":
    _MECH_CH = [c for c in CHANNELS if c not in ("background", "unknown")]
    _n_fold = 0
    for c in cds:
        if cds_channel.get(c) in _MECH_CH and cds_channel.get(c) != "inactivation":
            cds_channel[c] = "inactivation"
            _n_fold += 1
    print()
    print(f"CHANNEL_MODE='single': gộp {_n_fold:,} nút vào MỘT kênh cơ chế.")
    print("  Nền và 'unknown' giữ nguyên nên mẫu số của hợp lý cơ chế không đổi")
    print("  và con số so được trực tiếp với arm chín kênh.")

dist = collections.Counter(cds_channel.get(c, "unknown") for c in cds)
print("\nphân bố kênh SAU khi thêm nút giả:")
for ch in CHANNELS:
    if dist.get(ch):
        print(f"  {ch:<20}{dist[ch]:>10,}")

# ── BẢNG 3: PHÂN BỐ KÊNH CƠ CHẾ ──────────────────────────────────────────
_edge_ch = collections.Counter(cds_channel.get(c, "unknown")
                               for _s, c, _w in sample_cds)
emit_csv("t3_channels", [
    {"channel": ch, "n_nodes": dist.get(ch, 0),
     "n_evidence_edges": _edge_ch.get(ch, 0),
     "frac_edges": _r4(_edge_ch.get(ch, 0) / max(len(sample_cds), 1))}
    for ch in CHANNELS], tagged=True)

# ── BẢNG 4: CẶP ĐỘT BIẾN KHÔNG TÁCH ĐƯỢC (phần GIỚI HẠN của bài) ─────────
# Bảng này là trần phân giải của mọi phép truy ngược: hai ký hiệu có bao hàm
# 1,000 thì không phương pháp quy kết nào tách được đóng góp riêng của chúng
# từ dữ liệu quan sát. Đưa vào bài ở phần Limitations, không phải phụ lục.
emit_csv("t4_containment", [
    {"kind": ("equivalent" if k == "≡" else "contained"),
     "symbol_a": a, "symbol_b": b, "jaccard": _r4(j), "containment": _r4(o),
     "n_a": len(_sets.get(a, ())), "n_b": len(_sets.get(b, ()))}
    for k, a, b, j, o in _pairs], tagged=True)

emit_csv("t3_pseudo_nodes", [
    {"point_pooling": POINT_POOLING, "n_symbols_total": len(by_sym),
     "n_symbols_kept": _n_sym_kept, "n_point_nodes": n_mutnode,
     "n_absent_nodes": n_absnode, "n_pseudo_edges": len(_wp),
     "evidence_sum_log2": _r4(float(np.log2(1.0 + _wp).sum())) if len(_wp) else 0,
     "n_demoted_alleles": n_demote}], tagged=True)

# ── ĐẶC TRƯNG CÓ PHÂN BIỆT ĐƯỢC CÁC NÚT ĐỘT BIẾN KHÔNG? ──────────────────
# Câu hỏi này quyết định bài báo được phép claim gì, và trước giờ chưa ai đo.
#
# Mô hình tính bằng chứng bằng softplus(x_cds · u): x_cds quyết định TRỌNG SỐ,
# còn cạnh quyết định AI được nhận. Nếu hai nút POINT:: của cùng một gene có
# vector gần như trùng nhau thì mô hình KHÔNG THỂ học rằng gyrA_S83L quan
# trọng hơn gyrA_D87N — nó chỉ đếm "mẫu này mang mấy đột biến QRDR".
#
# Với vector k-mer 12 TF-IDF thì điều đó gần như chắc chắn: hai allele gyrA
# lệch nhau MỘT acid amin dùng chung mọi 12-mer trừ ~12 cái, trên ~2.600 vị
# trí. Đổi sang ESM gộp-trung-bình KHÔNG sửa được chuyện này — trung bình
# trên toàn chuỗi cũng xoá một thay thế đơn y hệt.
#
# Hệ quả nếu cosine ≈ 1: mọi kết quả D1 là hiệu ứng CẤU TRÚC (gộp cạnh, chia
# sẻ gradient), không phải hiệu ứng ĐẶC TRƯNG. Đó là claim MẠNH HƠN, không
# phải yếu hơn — nhưng phải nói ra, và phải bỏ mọi diễn giải kiểu "mô hình
# xếp hạng được từng đột biến theo mức độ nghiêm trọng".
def _cos_stats(rows):
    if len(rows) < 2:
        return None
    M = np.asarray(rows, dtype=np.float64)
    M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    K = M @ M.T
    iu = np.triu_indices(len(M), k=1)
    return float(K[iu].mean()), float(K[iu].min()), int(len(iu[0]))

_sep_rows = []
# (a) các ALLELE mang cùng một ký hiệu đột biến
for sym, cl in sorted(by_sym.items()):
    st = _cos_stats([cds_feat[cds_ix[c]] for c in cl if c in cds_ix])
    if st:
        _sep_rows.append({"comparison": "alleles_same_symbol", "group": sym,
                          "n_items": len(cl), "cos_mean": _r4(st[0]),
                          "cos_min": _r4(st[1]), "n_pairs": st[2]})
# (b) các nút POINT:: của cùng một GENE (đây là so sánh quyết định)
_by_gene = collections.defaultdict(list)
for pid, sym in point_group.items():
    _by_gene[str(sym).split("_")[0]].append(pid)
_pid_row = {pid: i for i, pid in enumerate(new_ids)}
for g, pids in sorted(_by_gene.items()):
    st = _cos_stats([new_rows[_pid_row[p]] for p in pids if p in _pid_row])
    if st:
        _sep_rows.append({"comparison": "POINT_nodes_same_gene", "group": g,
                          "n_items": len(pids), "cos_mean": _r4(st[0]),
                          "cos_min": _r4(st[1]), "n_pairs": st[2]})
# (c) nền so sánh: cds ngẫu nhiên khác gene — cosine của hai nút KHÔNG liên quan
_rng_s = np.random.default_rng(7)
_samp = _rng_s.choice(len(cds_feat), size=min(300, len(cds_feat)), replace=False)
_st_bg = _cos_stats([cds_feat[i] for i in _samp])
if _st_bg:
    _sep_rows.append({"comparison": "random_cds_background", "group": "-",
                      "n_items": len(_samp), "cos_mean": _r4(_st_bg[0]),
                      "cos_min": _r4(_st_bg[1]), "n_pairs": _st_bg[2]})

if _sep_rows:
    _a = [r["cos_mean"] for r in _sep_rows
          if r["comparison"] == "POINT_nodes_same_gene"]
    _b = _st_bg[0] if _st_bg else float("nan")
    print()
    print("ĐẶC TRƯNG CÓ TÁCH ĐƯỢC CÁC NÚT ĐỘT BIẾN KHÔNG?")
    print(f"  cosine giữa nút POINT:: cùng gene : {np.mean(_a):.4f}"
          if _a else "  (không gene nào có ≥2 nút POINT::)")
    print(f"  cosine giữa cds ngẫu nhiên (nền)  : {_b:.4f}")
    if _a and np.mean(_a) > 0.98:
        print("  -> GẦN NHƯ TRÙNG NHAU. Mô hình không phân biệt được các đột")
        print("     biến của cùng một gene bằng ĐẶC TRƯNG; nó chỉ phân biệt")
        print("     bằng TẬP MẪU MANG. Mọi kết quả D1 vì thế là hiệu ứng cấu")
        print("     trúc — nói rõ điều này trong bài, và KHÔNG diễn giải bảng")
        print("     xếp hạng như là mô hình đánh giá mức nghiêm trọng sinh học.")
        print("     (Đổi sang ESM gộp-trung-bình cũng không sửa được: trung")
        print("      bình trên toàn chuỗi xoá một thay thế đơn y hệt k-mer.)")
    elif _a:
        print("  -> đặc trưng CÓ tách được phần nào; kiểm tra xem phần tách")
        print("     được đó có tương ứng với đột biến hay chỉ là dòng phát sinh.")
emit_csv("t15_feature_separability", _sep_rows, tagged=True)

del fam_cds, cds_ix, smp_of_cds, muts_of_cds, new_ids, new_rows, new_edges
del fam_carriers_raw, family_feat_raw, families_raw    # v2: xong việc
gc.collect()

# ----------------------------------------------------------------------
# Cell 4e — DỰNG HeteroData VÀ CHẠY PREFLIGHT
cohort = Cohort(
    samples=samples, cds=cds, mutations=mutations, families=families, drugs=drugs,
    sample_cds=sample_cds, cds_mutation=cds_mutation, cds_family=cds_family,
    mutation_family=mutation_family, cds_channel=cds_channel, cds_feat=cds_feat,
    mutation_feat=mutation_feat, family_feat=family_feat,
    labels=labels, clade=clade_dict,
)
data = to_hetero_data(cohort)

# PREFLIGHT chạy TRƯỚC khi xoá sample_cds — nó cần đếm số cạnh rơi im lặng.
problems = preflight(data, drugs, raw_sample_cds=sample_cds, cds_ids=cds,
                     sample_ids=samples, raw_graph_edges=N_GRAPH_EDGES)

# `sample_cds` bị xoá ngay dưới đây để tiết kiệm bộ nhớ (gần 10 triệu tuple).
# Rút trước thứ cell 4f2 cần: với mỗi thuốc, tập mẫu mang ít nhất một phần tử
# mà AMRFinder nói là gây kháng chính thuốc đó. Chỉ 11 tập, không tốn gì.
# CHỈ tính phần tử thuộc kênh CƠ CHẾ thật. Lần chạy trước tôi quên điều kiện
# này và chỉ số ra 100% cho cả 11 thuốc — vô nghĩa. Nguyên nhân: nhánh dự phòng
# theo tên họ vẫn gán `cds_drugclass` cho phần tử nền (một họ khớp quy tắc
# efflux được gán {CIP, CTZ...} rồi bị hạ xuống 'background'), nên gần như mẫu
# nào cũng "có cơ chế". Phải loại nền ra thì con số mới có nghĩa.
_MECH = set(CHANNELS) - {"background", "unknown"}
has_mech = collections.defaultdict(set)
elem_carriers = collections.defaultdict(set)   # từng phần tử cơ chế → mẫu mang
elem_drugs = {}
for _s, _c, _w in sample_cds:
    if cds_channel.get(_c) not in _MECH:
        continue
    _dc = cds_drugclass.get(_c, ())
    if _dc:
        elem_carriers[_c].add(_s)
        elem_drugs[_c] = _dc
    for _d in _dc:
        has_mech[_d].add(_s)
print(f"\nmẫu mang ≥1 cơ chế đúng lớp thuốc: "
      + ", ".join(f"{d} {len(has_mech[d]):,}" for d in drugs))

# Số bản sao: đồ thị gốc là đồ thị ĐƠN nên mỗi (mẫu, cds) chỉ có một cạnh —
# `copy` luôn = 1.0. Nghĩa là hệ số log2(1+copy) trong ChannelEvidence luôn
# bằng 1 và KHÔNG làm gì cả. Nói rõ ra để không ai tưởng mô hình đang dùng
# số bản sao. Muốn dùng thật thì cần độ sâu đọc hoặc đếm số lần cds xuất hiện
# trong từng bộ gen — thông tin đó đã mất khi dựng graphml.
_cp = {w for _, _, w in sample_cds[:100000]}
if _cp == {1.0}:
    print("  ! copy_number hằng = 1.0 → log2(1+copy) luôn = 1, không có tác dụng.")
    print("    Cơ chế kháng do KHUẾCH ĐẠI GENE (blaTEM-1 nhiều bản sao gây kháng")
    print("    AMC) vì thế vô hình với mô hình. Xem chú thích ở cell 4f2.")
del _cp

del cohort, sample_cds, cds_mutation, cds_family, mutation_family
del cds_feat, mutation_feat, family_feat
gc.collect()

assert not problems, ("Sửa các dòng ✗ ở trên trước khi huấn luyện. Dòng ! là cảnh "
                      "báo, không chặn — đọc rồi quyết định.")

# ----------------------------------------------------------------------
# Cell 4f — CHIA DỮ LIỆU   (sửa lỗi 1 — lỗi nặng nhất về mặt phương pháp)
#
# Bản cũ nạp `test_samples` vào `val_mask`, rồi `train_model` dùng val_mask cho
# early stopping VÀ để chọn `best_state`. Nghĩa là tập test tham gia chọn mô
# hình — mọi con số báo cáo sau đó đều lạc quan giả, và không còn tập nào sạch.
#
# Bản này tách validation RA KHỎI train, và tách theo ST để val không chứa cùng
# dòng phát sinh với train (chia ngẫu nhiên cho hiệu năng đẹp và bảng gene sai).
s_ix = {s: i for i, s in enumerate(samples)}
n = len(samples)

with open(train_samples) as f: train_ids = set(json.load(f))
with open(test_samples)  as f: test_ids  = set(json.load(f))

train_pool = torch.zeros(n, dtype=torch.bool)
test_mask  = torch.zeros(n, dtype=torch.bool)
for s in train_ids:
    if s in s_ix: train_pool[s_ix[s]] = True
for s in test_ids:
    if s in s_ix: test_mask[s_ix[s]] = True
print(f"train_ids khớp {int(train_pool.sum()):,}/{len(train_ids):,} · "
      f"test_ids khớp {int(test_mask.sum()):,}/{len(test_ids):,}")
assert not bool((train_pool & test_mask).any()), "train và test chồng lấn!"

clade = data["sample"].clade.cpu().numpy()
pool = train_pool.nonzero(as_tuple=True)[0].numpy()
rng = np.random.default_rng(0)
sts = rng.permutation(np.unique(clade[pool]))
val_sts = set(sts[: max(1, len(sts) // 5)].tolist())
val_mask = torch.zeros(n, dtype=torch.bool)
val_mask[[i for i in pool if clade[i] in val_sts]] = True
train_mask = train_pool & ~val_mask

y = data["sample"].y
for nm, m in (("train", train_mask), ("val", val_mask), ("test", test_mask)):
    lab = int((m.unsqueeze(1) & (y != MISSING)).sum())
    print(f"  {nm:<6}{int(m.sum()):>7,} mẫu · {lab:>8,} ô nhãn · "
          f"{len(set(clade[m.numpy()])):>4} ST")

# ── BẢNG 5: PHÉP CHIA THEO ST ────────────────────────────────────────────
# Tách theo ST chứ không ngẫu nhiên: mẫu cùng ST không được nằm hai bên.
emit_csv("t5_split", [
    {"split": nm, "n_samples": int(m.sum()),
     "n_label_cells": int((m.unsqueeze(1) & (y != MISSING)).sum()),
     "n_ST": len(set(clade[m.numpy()]))}
    for nm, m in (("train", train_mask), ("val", val_mask),
                  ("test", test_mask))], tagged=False)

# ----------------------------------------------------------------------
# Cell 4f2 — HAI ĐƯỜNG CƠ SỞ PHẢI VƯỢT   (MỚI — cell quan trọng nhất để đọc kết quả)
#
# Ma trận thuốc × kênh của lần chạy trước cho thấy 12 thuốc có gần như CÙNG MỘT
# hồ sơ cơ chế (tương quan thấp nhất giữa hai thuốc bất kỳ là 0,905; một thành
# phần chính giải thích 99,8% phương sai). CIP và CTZ cùng hồ sơ là chuyện không
# thể có về vi sinh. Có hai cách giải thích, và chúng dẫn tới hai hành động
# hoàn toàn khác nhau:
#
#   (1) Mô hình chỉ học ĐƯỢỢC dòng phát sinh loài (ST/clade). Các thuốc trông
#       giống nhau vì tất cả đều được đoán từ cùng một biến "chủng nào".
#   (2) Bản thân NHÃN đã cộng tuyến. Nếu mẫu kháng CTX thì gần như chắc chắn
#       kháng cả CXM, AMP, AMX... thì hạng-1 đã là nghiệm gần tối ưu, và mô
#       hình không sai khi hội tụ về đó.
#
# Không đo thì không phân biệt được. Hai đường cơ sở dưới đây đo thẳng.

# ── ĐƯỜNG CƠ SỞ A: chỉ dùng ST, không dùng một gene nào ─────────────────────
# Với mỗi (ST, thuốc), lấy hạng đa số trong TRAIN; ST lạ thì lấy hạng đa số
# toàn cục. Đây là toàn bộ thông tin dòng phát sinh loài, không hơn.
yv = data["sample"].y.cpu().numpy()
cl = data["sample"].clade.cpu().numpy()
tr = train_mask.cpu().numpy()

def bal_acc(t, p):
    t, p = np.asarray(t), np.asarray(p)
    out = []
    for k in (0, 2):
        m = t == k
        if m.sum():
            out.append((p[m] == k).mean())
    return float(np.mean(out)) if len(out) == 2 else float("nan")

print("ĐƯỜNG CƠ SỞ A — CHỈ DÙNG ST (không dùng gene, không dùng đột biến)")
print(f"  {'thuốc':<8}{'n test':>8}{'bal-acc ST':>12}")
base_st = {}
for d, name in enumerate(drugs):
    lab = yv[:, d] != MISSING
    glob = 2 if (yv[tr & lab, d] == 2).mean() > .5 else 0
    tab = {}
    for c in np.unique(cl):
        m = tr & lab & (cl == c)
        if m.sum():
            tab[c] = 2 if (yv[m, d] == 2).mean() > .5 else 0
    te = test_mask.cpu().numpy() & lab
    pred = np.array([tab.get(c, glob) for c in cl[te]])
    base_st[name] = bal_acc(yv[te, d], pred)
    print(f"  {name:<8}{int(te.sum()):>8}{base_st[name]:>12.3f}")
print(f"  {'TRUNG BÌNH':<8}{'':>8}{np.nanmean(list(base_st.values())):>12.3f}")
print("\n  → Mô hình GNN phải VƯỢT con số này. Bằng hoặc thua nghĩa là toàn bộ")
print("    tín hiệu nó dùng đã nằm sẵn trong ST, và bảng xếp hạng gene sinh ra")
print("    từ nó là chỉ dấu đồng-mang theo dòng, KHÔNG phải cơ chế nhân quả.")

# ── ĐƯỜNG CƠ SỞ B: nhãn có cộng tuyến tới mức nào ───────────────────────────
print("\n\nĐƯỜNG CƠ SỞ B — CẤU TRÚC HẠNG CỦA CHÍNH NHÃN")
D = len(drugs)
C = np.full((D, D), np.nan)
for i in range(D):
    for j in range(D):
        m = (yv[:, i] != MISSING) & (yv[:, j] != MISSING)
        if m.sum() > 30:
            a, b = yv[m, i] == 2, yv[m, j] == 2
            if a.std() > 0 and b.std() > 0:
                C[i, j] = np.corrcoef(a, b)[0, 1]
print(f"  {'':<6}" + "".join(f"{d[:4]:>6}" for d in drugs))
for i, d in enumerate(drugs):
    print(f"  {d:<6}" + "".join("     ." if np.isnan(C[i, j]) else f"{C[i,j]:>6.2f}"
                                for j in range(D)))
Cf = np.nan_to_num(C, nan=0.0)
np.fill_diagonal(Cf, 1.0)
ev = np.sort(np.linalg.eigvalsh(Cf))[::-1]
ev = np.clip(ev, 0, None)
print(f"\n  phổ trị riêng: {np.round(ev / ev.sum(), 3)}")
print(f"  thành phần 1 giải thích {ev[0]/ev.sum():.1%} phương sai của nhãn")
print(f"  hạng hiệu dụng (exp của entropy phổ): "
      f"{np.exp(-(ev/ev.sum() * np.log(ev/ev.sum() + 1e-12)).sum()):.2f} / {D}")
print("\n  → Nếu hạng hiệu dụng ≈ 1–2 thì 12 thuốc thực chất là 1–2 bài toán,")
print("    và việc mô hình gộp chúng lại là ĐÚNG chứ không phải lỗi. Nếu hạng")
print("    hiệu dụng ≥ 4 mà ma trận thuốc × kênh vẫn hạng 1 thì lỗi ở mô hình.")

# ── TRẦN GIẢI THÍCH ĐƯỢC: bao nhiêu mẫu R có cơ chế trong dữ liệu? ────────
# Đây là chỉ số về DỮ LIỆU, không phải về mô hình — tính được trước khi huấn
# luyện. Với mỗi thuốc, đếm xem trong số mẫu KHÁNG, bao nhiêu mẫu mang ít nhất
# một phần tử mà AMRFinder nói là gây kháng chính thuốc đó.
#
# Mẫu R mà KHÔNG mang phần tử nào như vậy là mẫu mà cơ chế kháng của nó không
# có mặt trong đồ thị. Mô hình không thể giải thích chúng bằng cơ chế; muốn
# đoán đúng thì chỉ còn cách bám vào dòng phát sinh loài. Tỉ lệ này là TRẦN
# TRÊN của phần hiệu năng có thể quy cho cơ chế.
_have = has_mech          # dựng ở cell 4e, trước khi sample_cds bị xoá
_yv = data["sample"].y.cpu().numpy()
# BA LẦN TÔI LÀM HỎNG CHỈ SỐ NÀY THEO CÙNG MỘT KIỂU: dựng một biến NHỊ PHÂN
# rồi nó bão hoà.
#   lần 1: đếm "mẫu R có mang cơ chế" → 100% mọi thuốc (tính cả gene nền)
#   lần 2: thêm cột mang|S → vẫn 100%/100% cho CẢ 7 β-lactam
# Lý do lần 2: "mang ÍT NHẤT MỘT gene được coi là gây kháng thuốc này" đúng với
# gần như mọi mẫu — blaTEM có ở hầu hết E. coli, và các nút ::absent lại được
# gán cho toàn bộ nhóm β-lactam. Câu hỏi lâm sàng KHÔNG phải "có mang bla nào
# không" mà là "mang bla NÀO": blaTEM-1 cho AMP-R/CTX-S, blaCTX-M-15 cho cả hai.
#
# Nên phải đo ở mức TỪNG PHẦN TỬ: với mỗi thuốc, tìm phần tử tách R khỏi S tốt
# nhất và báo cáo chính nó. Chỉ số này không bão hoà, và nó nêu tên gene.
print("\nTRẦN GIẢI THÍCH ĐƯỢC (thuộc tính của dữ liệu, không phải của mô hình)")
_yv = data["sample"].y.cpu().numpy()
print(f"  {'thuốc':<7}{'n R':>6}{'n S':>6}{'≥1|R':>7}{'≥1|S':>7}"
      f"   {'phần tử tách tốt nhất':<24}{'|R':>6}{'|S':>6}{'CHÊNH':>8}")
best_elem = {}
for _di, _name in enumerate(drugs):
    _Rset = {samples[i] for i in range(len(samples)) if _yv[i, _di] == 2}
    _S = {samples[i] for i in range(len(samples)) if _yv[i, _di] == 0}
    if not _Rset or not _S:
        continue
    _ar = len(_Rset & has_mech[_name]) / len(_Rset)
    _as = len(_S & has_mech[_name]) / len(_S)
    _bb = (None, 0.0, 0.0, -1.0)
    for _c, _car in elem_carriers.items():
        if _name not in elem_drugs.get(_c, ()):
            continue
        _pr, _ps = len(_Rset & _car) / len(_Rset), len(_S & _car) / len(_S)
        if _pr - _ps > _bb[3]:
            _bb = (_c, _pr, _ps, _pr - _ps)
    best_elem[_name] = _bb
    _id = str(_bb[0]) if _bb[0] else ""
    _nm = (_id if _id.startswith("POINT::") or "::absent" in _id
           else str(cds_amrname.get(_bb[0], _id)) or "(không có)")
    print(f"  {_name:<7}{len(_Rset):>6}{len(_S):>6}{_ar:>7.0%}{_as:>7.0%}"
          f"   {_nm[:22]:<24}{_bb[1]:>6.0%}{_bb[2]:>6.0%}{_bb[3]:>+8.0%}")
if best_elem:
    print(f"  {'TB':<7}{'':>6}{'':>6}{'':>7}{'':>7}   {'':<24}{'':>6}{'':>6}"
          f"{np.mean([v[3] for v in best_elem.values()]):>+8.0%}")
print("\n  Cột '≥1' bão hoà ở 100% với β-lactam vì blaTEM có ở hầu hết E. coli —")
print("  nó KHÔNG nói được gì. CHÊNH của phần tử tốt nhất mới là chỉ số thật:")
print("    chênh cao → có một gene cụ thể tách được R khỏi S")
print("    chênh ~0  → không gene nào trong dữ liệu tách được; điểm số cao ở")
print("                thuốc đó chỉ có thể đến từ đồng-mang hoặc từ dòng")
if best_elem:
    _bad = sorted(best_elem.items(), key=lambda kv: kv[1][3])[:3]
    print("  Thấp nhất: " + ", ".join(f"{k} {v[3]:+.0%}" for k, v in _bad))
del _yv

# ── ĐƯỜNG CƠ SỞ C: LÁNG GIỀNG GẦN NHẤT THEO BỘ GEN PHỤ ─────────────────────
# Đây là đối chứng CÒN THIẾU, và là cái quan trọng nhất trong ba cái.
#
# Vượt được đường cơ sở A (chỉ ST) KHÔNG chứng minh mô hình học cơ chế. ST là
# nhãn dòng phát sinh RẤT THÔ — mỗi ST gộp hàng trăm chủng khác nhau. Một mô
# hình chỉ đơn thuần "tìm chủng giống nhất trong tập huấn luyện rồi chép nhãn"
# cũng vượt ST dễ dàng, mà không dùng một chút cơ chế nào.
#
# Đường cơ sở C chính là mô hình đó: k láng giềng gần nhất theo độ tương đồng
# Jaccard trên ma trận có-mặt/vắng-mặt của bộ gen phụ. Không kênh, không cơ
# chế, không đột biến — thuần tuý "chủng nào giống chủng nào".
#
# CÁCH ĐỌC:
#   GNN ≫ C  → mô hình dùng thông tin mà phép so khớp dòng không có. Đáng tin.
#   GNN ≈ C  → mô hình là một máy so khớp dòng tinh vi. Số liệu vẫn đúng trên
#              quần thể này, nhưng bảng xếp hạng gene KHÔNG được diễn giải
#              nhân quả, và mô hình sẽ hỏng ở quần thể có cấu trúc dòng khác.
print("\n\nĐƯỜNG CƠ SỞ C — k-LÁNG GIỀNG THEO BỘ GEN PHỤ (không dùng cơ chế)")
KNN_K = 5
import scipy.sparse as sp

_tr = train_mask.cpu().numpy().nonzero()[0]
_te = test_mask.cpu().numpy().nonzero()[0]
# DÙNG ẢNH CHỤP từ cell 4d, KHÔNG dựng lại từ `data`: sau DROP_BACKGROUND thì
# `data` chỉ còn cạnh cơ chế, và đối chứng DÒNG sẽ biến thành đối chứng CƠ CHẾ.
_fr, _fk, _fns, _fnc = full_presence
# scipy.sparse chứ không phải torch.sparse: torch.sparse.mm phát UserWarning về
# 'sparse invariant checks' và ở đây ta không cần autograd.
M = sp.csr_matrix((np.ones(len(_fr), dtype=np.float32), (_fr, _fk)),
                  shape=(_fns, _fnc))
M.data[:] = 1.0                       # có/không, bỏ số bản sao
deg = np.asarray(M.sum(1)).ravel()
INTER = np.asarray((M[_te] @ M[_tr].T).todense())
JACC = INTER / np.maximum(deg[_te][:, None] + deg[_tr][None, :] - INTER, 1)
nn_ix = np.argsort(-JACC, axis=1)[:, :KNN_K]

yv2 = data["sample"].y.cpu().numpy()
base_knn = {}
print(f"  {'thuốc':<8}{'n test':>8}{'bal-acc kNN':>13}")
for d, name in enumerate(drugs):
    pr, tt = [], []
    for r, i_ in enumerate(_te):
        if yv2[i_, d] == MISSING:
            continue
        v = [yv2[_tr[j], d] for j in nn_ix[r] if yv2[_tr[j], d] != MISSING]
        if not v:
            continue
        pr.append(2 if np.mean([x == 2 for x in v]) > .5 else 0)
        tt.append(yv2[i_, d])
    base_knn[name] = bal_acc(tt, pr)
    print(f"  {name:<8}{len(tt):>8}{base_knn[name]:>13.3f}")
print(f"  {'TRUNG BÌNH':<8}{'':>8}{np.nanmean(list(base_knn.values())):>13.3f}")
print(f"\n  (độ tương đồng Jaccard trung bình với láng giềng gần nhất: "
      f"{JACC.max(1).mean():.3f})")
# ── BẢNG 6 (phần đường cơ sở): SÀN DÒNG PHÁT SINH ────────────────────────
# Cột GNN được cell 4g ghi thêm vào bảng t6_decomposition. Ở đây chỉ có hai
# đường cơ sở, vì mô hình chưa chạy.
emit_csv("t6_baselines", [
    {"drug": nm,
     "bal_acc_ST_only": _r4(base_st.get(nm, float("nan"))),
     "bal_acc_kNN_accessory": _r4(base_knn.get(nm, float("nan")))}
    for nm in drugs], tagged=False)
emit_csv("t6_baselines_meta", [
    {"knn_k": KNN_K,
     "mean_jaccard_to_NN": _r4(float(JACC.max(1).mean())),
     "mean_bal_ST": _r4(float(np.nanmean(list(base_st.values())))),
     "mean_bal_kNN": _r4(float(np.nanmean(list(base_knn.values())))),
     "note": ("Jaccard tinh tren he gene phu VAN CON chua cac yeu to AMR "
              "-> day la UOC LUONG THUA cho phan dong phat sinh")}],
    tagged=False)

del JACC, INTER, M, deg, nn_ix, _fr, _fk
del yv, cl, tr, C, Cf, ev
gc.collect()

# ----------------------------------------------------------------------
# Cell 4f3 — ĐƯỜNG CƠ SỞ D: DÒNG PHÁT SINH ĐÃ LOẠI YẾU TỐ KHÁNG   (MỚI)
#
# Đường cơ sở C (cell 4f2) tính Jaccard trên TOÀN BỘ bộ gen phụ — trong đó
# VẪN CÒN chính các gene kháng thuốc. Nên nó không phải đường cơ sở "chỉ dòng
# phát sinh": nó là "dòng phát sinh CỘNG resistome". Hệ quả có hướng rõ ràng:
# nó ĐÁNH GIÁ QUÁ CAO phần quy được cho dòng, và do đó khoảng cách GNN − C là
# ĐÁNH GIÁ QUÁ THẤP phần quy được cho cơ chế.
#
# Đó là một sai lệch có lợi cho bài báo, nên nó KHÔNG phải một giới hạn để
# thú nhận mà là một con số phải siết lại. Cell này siết:
#
#   D1  bỏ mọi allele mà AMRFinderPlus gọi tên (gồm cả dòng POINT)
#   D2  bỏ luôn toàn bộ HỌ GENE chứa bất kỳ allele nào như vậy — chặt hơn,
#       vì một họ có thể vừa chứa allele kháng vừa chứa allele nhạy và phép
#       lọc mức allele để lại các allele "chị em" mang gần hết thông tin
#
# Đọc: nếu D ≈ C thì resistome không đóng góp gì cho phép so khớp dòng và
# +0,234 đứng nguyên. Nếu D < C thì chênh lệch thật LỚN HƠN 0,234, và bài báo
# phải báo cáo con số của D chứ không phải của C.
print()
print("ĐƯỜNG CƠ SỞ D — kNN SAU KHI LOẠI YẾU TỐ KHÁNG KHỎI BỘ GEN PHỤ")

import scipy.sparse as sp

# Cell 4f2 xoá các biến trung gian của nó ở cuối, nên lấy lại từ ảnh chụp.
# Dùng ĐÚNG `full_presence` như cell 4f2 để hai đường cơ sở so được với nhau.
_fr, _fk, _fns, _fnc = full_presence
_tr = train_mask.cpu().numpy().nonzero()[0]
_te = test_mask.cpu().numpy().nonzero()[0]

_annot = {c for c in cds if c in amr_of_cds or c in point_of_cds}
_annot_fam = {fam_of[c] for c in _annot if c in fam_of}
_drop1 = {j for j in range(_fnc) if j < len(cds) and cds[j] in _annot}
_drop2 = set(_drop1) | {j for j in range(_fnc)
                        if j < len(cds) and fam_of.get(cds[j]) in _annot_fam}
print(f"  {len(_annot):,} allele có chú giải trên {len(_annot_fam):,} họ")
print(f"  D1 loại {len(_drop1):,} cột · D2 loại {len(_drop2):,} cột "
      f"trên {_fnc:,}")

base_d = {}
knn_pred = {}          # lưu dự đoán để cell 4g3 bootstrap
_yv3 = data["sample"].y.cpu().numpy()

def _knn_baseline(drop_cols, tag):
    keep = np.setdiff1d(np.arange(_fnc), np.fromiter(drop_cols, dtype=np.int64,
                                                     count=len(drop_cols)))
    _m = sp.csr_matrix((np.ones(len(_fr), dtype=np.float32), (_fr, _fk)),
                       shape=(_fns, _fnc))[:, keep]
    _m.data[:] = 1.0
    dg = np.asarray(_m.sum(1)).ravel()
    it = np.asarray((_m[_te] @ _m[_tr].T).todense())
    ja = it / np.maximum(dg[_te][:, None] + dg[_tr][None, :] - it, 1)
    nn = np.argsort(-ja, axis=1)[:, :KNN_K]
    out, preds = {}, {}
    for d, name in enumerate(drugs):
        pr, tt, ix = [], [], []
        for r, i_ in enumerate(_te):
            if _yv3[i_, d] == MISSING:
                continue
            v = [_yv3[_tr[j], d] for j in nn[r] if _yv3[_tr[j], d] != MISSING]
            if not v:
                continue
            pr.append(2 if sum(1 for x in v if x == 2) * 2 >= len(v) else 0)
            tt.append(int(_yv3[i_, d]))
            ix.append(int(i_))
        if tt:
            out[name] = bal_acc(np.array(tt), np.array(pr))
            preds[name] = (np.array(ix), np.array(tt), np.array(pr))
    print(f"  {tag:<6}Jaccard TB tới láng giềng {ja.max(1).mean():.3f} · "
          f"bal-acc TB {np.nanmean(list(out.values())):.3f}")
    return out, preds

base_d["D1_no_amr_allele"], knn_pred["D1"] = _knn_baseline(_drop1, "D1")
base_d["D2_no_amr_family"], knn_pred["D2"] = _knn_baseline(_drop2, "D2")

print()
print(f"  {'thuốc':<8}{'C (đủ)':>9}{'D1':>8}{'D2':>8}{'C−D2':>8}")
for name in drugs:
    _c = base_knn.get(name, float("nan"))
    _d1 = base_d["D1_no_amr_allele"].get(name, float("nan"))
    _d2 = base_d["D2_no_amr_family"].get(name, float("nan"))
    print(f"  {name:<8}{_c:>9.3f}{_d1:>8.3f}{_d2:>8.3f}{_c - _d2:>+8.3f}")
_mc = float(np.nanmean(list(base_knn.values())))
_m1 = float(np.nanmean(list(base_d["D1_no_amr_allele"].values())))
_m2 = float(np.nanmean(list(base_d["D2_no_amr_family"].values())))
print(f"  {'TB':<8}{_mc:>9.3f}{_m1:>8.3f}{_m2:>8.3f}{_mc - _m2:>+8.3f}")
print()
print("  CÁCH ĐỌC: D2 là đường cơ sở dòng phát sinh SẠCH nhất ở đây. Chênh")
print("  lệch của mô hình phải báo cáo so với D2, không so với C — C còn chứa")
print("  resistome nên nó không phải đối chứng dòng thuần tuý.")
if _mc - _m2 < 0.01:
    print("  Chênh C−D2 dưới 0,01: resistome gần như không giúp phép so khớp")
    print("  dòng, nên con số cũ đứng nguyên và đây là tin tốt cho bài.")

emit_csv("t6b_baselines_amr_free", [
    {"drug": nm,
     "bal_acc_kNN_full": _r4(base_knn.get(nm, float("nan"))),
     "bal_acc_kNN_no_amr_allele": _r4(base_d["D1_no_amr_allele"].get(nm, float("nan"))),
     "bal_acc_kNN_no_amr_family": _r4(base_d["D2_no_amr_family"].get(nm, float("nan"))),
     "n_annotated_alleles_dropped": len(_drop1),
     "n_columns_dropped_family": len(_drop2)}
    for nm in drugs], tagged=False)

del _annot, _annot_fam
gc.collect()

# ----------------------------------------------------------------------
# Cell 4g — HUẤN LUYỆN NHIỀU SEED   (thay cho một lần chạy duy nhất)
#
# LÝ DO. Ba lần so sánh cấu hình gần đây đều kết thúc bằng cùng một câu:
# "chênh +0,005 / +0,011 — không phân biệt được với nhiễu". Không phân biệt
# được vì CHƯA BAO GIỜ ĐO NHIỄU. Mỗi cấu hình chạy đúng một lần, mà một lần
# thì không có phương sai để đem ra so.
#
# Cell này chạy K seed. Mỗi seed đổi HAI thứ — đúng bằng những thứ sẽ đổi nếu
# anh chạy lại toàn bộ quy trình từ đầu:
#     1. khởi tạo trọng số và dropout      (torch.manual_seed)
#     2. ST nào rơi vào validation         (np.random.default_rng)
# Tập TEST không đổi: nó đến từ file và không tham gia chọn mô hình.
#
# Chỉ đổi (1) là ĐO THIẾU. val split quyết định early stopping và best_state,
# nên nó là một phần của quy trình huấn luyện chứ không phải hằng số. Nếu chỉ
# đổi khởi tạo, sd đo được sẽ nhỏ hơn thật và mọi so sánh sau đó quá dễ dãi.
#
# GHÉP CẶP THEO SEED — đây mới là chỗ lấy được độ nhạy. Hai cấu hình chạy cùng
# danh sách SEEDS sẽ dùng CÙNG val split và CÙNG khởi tạo ở mỗi seed, nên hiệu
# số theo từng seed là hiệu số GHÉP CẶP: phần nhiễu chung bị khử. Cell 4g2 làm
# phép so đó từ hai file JSON mà cell này ghi ra.
# Chỉ khai báo những kiểu nút THỰC SỰ có trong đồ thị. Mặc định không có
# tầng mutation, nên ElementEncoder chỉ dựng lift cho cds và gene_family.
in_dims = {
    "cds":         data["cds"].x.size(1),
    "gene_family": data["gene_family"].x.size(1),
}
if "mutation" in data.node_types:
    in_dims["mutation"] = data["mutation"].x.size(1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = data.to(device)
train_mask, val_mask, test_mask = (m.to(device) for m in (train_mask, val_mask, test_mask))

BINARY = int((data["sample"].y == 1).sum()) == 0
print(f"nhãn: {'NHỊ PHÂN S/R — dùng một ngưỡng' if BINARY else 'ba hạng S/I/R — hai ngưỡng'}")

def build_model():
    return AmrChannelGNN(in_dims=in_dims, n_drugs=len(drugs), hidden=64, heads=4,
                         layers=2, rank=16, topk_per_channel=TOPK,
                         dropout=0.2, binary=BINARY).to(device)

# Chạy MỘT lần trước vòng lặp: mô hình lành mạnh phải overfit nổi 50 mẫu.
print("kiểm tra khả năng overfit:")
overfit_check(build_model, data, n=50, epochs=250)

# ═══ CẤU HÌNH ════════════════════════════════════════════════════════════
SEEDS   = [int(_x) for _x in _A.seeds.split(",")]
# THỜI GIAN: nhân đúng len(SEEDS) lần. Muốn thăm dò trước thì để [0, 1, 2],
# sd của 3 seed đã đủ nói cấu hình có đáng chạy tiếp hay không.

import time, json, gc, os

# ── TÊN LẦN CHẠY SUY TỪ CẤU HÌNH, KHÔNG GÕ TAY ───────────────────────────
# Lần trước hai lần chạy khác cấu hình đều để RUN_TAG="all" vì người chạy quên
# sửa. Cả hai ghi đè lên seeds_all.json, nên cell 4g2 không bao giờ so được, và
# hai lần chạy mang nhãn sai trong suốt phần phân tích.
# Để máy đặt tên thì lỗi đó không xảy ra được.
_cfg = {}
for _k in ("MUTATION_MODE", "POINT_POOLING", "CHANNEL_MODE", "MIN_PREV_POINT",
           "DROP_BACKGROUND",
           "TOPK", "I_POLICY", "DROP_DRUGS",
           "MUT_MIN_PREV", "MUT_MAX_PREV_FRAC", "MIN_PREV", "MAX_PREV_FRAC",
           # v2
           "FAMILY_MODE", "MAX_PREV_FAM_FRAC", "CORE_FAMILY_FILTER",
           "CORE_RESCUE", "REQUIRE_FAMILY", "ABSENT_CARRIERS"):
    if _k in globals():
        _v = globals()[_k]
        _cfg[_k] = sorted(_v) if isinstance(_v, (set, frozenset)) else _v
# v2: TÊN ĐỒ THỊ. Lần so đồ thị cũ/mới trước đây ra "cấu hình trùng khít, 0 khác
# biệt" dù hai lần chạy dùng hai graphml khác nhau — vì không khoá nào ghi đồ thị.
_cfg["GRAPH"] = os.path.basename(str(globals().get("master_graph", "")))

# run_tag() dựng ở cell 1 và cũng là hàm emit_csv() dùng để đặt tên file, nên
# tên bảng CSV và tên seeds_*.json không thể lệch nhau.
RUN_TAG = run_tag()
print(f"RUN_TAG = {RUN_TAG!r}  (suy từ cấu hình, không gõ tay)")

# Va chạm tên được bắt Ở ĐÂY, trước khi tốn một giờ huấn luyện.
_fn = os.path.join(CSV_DIR, f"seeds_{RUN_TAG}.json")
if os.path.exists(_fn):
    try:
        _prev = json.load(open(_fn)).get("config", {})
    except Exception:
        _prev = {}
    if _prev and _prev != _cfg:
        print(f"  ! {_fn} đã có sẵn nhưng CẤU HÌNH KHÁC")
        print(f"    file cũ: {_prev}")
        print(f"    bây giờ: {_cfg}")
        raise RuntimeError(
            f"{_fn} đã có sẵn với cấu hình khác. Ghi đè sẽ làm hỏng phép so "
            "ghép cặp ở cell 4g2 — xoá file cũ hoặc gán RUN_TAG thủ công.")
    print(f"  ({_fn} đã có, cùng cấu hình — sẽ ghi đè)")

# ── đối chiếu lớp thuốc, bản vector hoá ───────────────────────────────────
# Bản ở cell 4h lặp Python trên TỪNG cạnh bằng chứng. Chạy một lần thì chịu
# được; chạy 5 lần thì không. Dựng sẵn bảng cds × thuốc một lần rồi nhân ma
# trận. Kết quả bằng đúng bản cũ — cùng tử số, cùng mẫu số.
_cds_dc = np.zeros((len(data.cds_ids), len(drugs)), dtype=bool)
for _j, _cid in enumerate(data.cds_ids):
    _dc = cds_drugclass.get(_cid, ())
    for _d, _nm in enumerate(drugs):
        if _nm in _dc:
            _cds_dc[_j, _d] = True
print(f"bảng đối chiếu lớp thuốc: {_cds_dc.sum():,} cặp (cds, thuốc) hợp lý "
      f"trên {_cds_dc.size:,} ô")

# ══ D1 — KHỐI LƯỢNG QUY KẾT RƠI VÀO ĐỘT BIẾN ĐÃ CURATE ═══════════════════
# "hợp lý cơ chế" ở dưới đếm MỌI nút đúng lớp thuốc, kể cả gene thu nạp
# (blaCTX-M, aac(6')-Ib-cr...). Chỉ số ở đây HẸP HƠN và là thứ D1 cần: phần
# khối lượng bằng chứng rơi đúng vào các nút ĐỘT BIẾN ĐÃ CURATE.
#
# CỘNG LẠI THEO KÝ HIỆU, không theo nút. Đây là điều kiện để phép so trung
# thực: nhánh 'allele' rải cùng một lượng bằng chứng lên nhiều nút, nên nếu
# không cộng lại thì chênh lệch đo được chỉ là hệ quả số học của việc chia
# nhỏ, chứ không nói gì về mô hình.
#
# GIẢ THUYẾT ĐANG KIỂM: cộng lại VẪN KHÔNG BÙ ĐƯỢC. Với biểu diễn mức allele,
# mỗi nút chỉ nhận gradient từ một phần nhỏ số mẫu mang đột biến, nên học ra
# trọng số yếu hơn và cả khối tụt xuống dưới các nút khác. Nếu tổng theo ký
# hiệu ra NHƯ NHAU ở hai nhánh thì giả thuyết SAI — và đó là một kết quả có
# giá trị, không phải một thất bại. Cell này được viết để nói được cả hai
# chiều, không phải để xác nhận chiều mong muốn.
if "point_group" not in globals():
    point_group = {}
    print("  ! point_group không có (cell 4d2 bản cũ) — chỉ số D1 sẽ bằng 0.")

_N_CDS = len(data.cds_ids)
_pt_sym = np.array([str(point_group.get(c, "")) for c in data.cds_ids], dtype=object)
_pt_ix = np.flatnonzero(_pt_sym != "")
_REL = list(evidence_relations())
_BGCH = ("background", "unknown")

# Bậc bằng chứng cơ chế của từng nút. Đồ thị không đổi giữa các seed nên tính
# một lần; dùng để dựng TẬP GIẢ khớp tần suất.
_deg = np.zeros(_N_CDS, dtype=np.int64)
for _ci, _ch in enumerate(CHANNELS):
    if _ch in _BGCH or _REL[_ci] not in data.edge_types:
        continue
    _deg += np.bincount(data[_REL[_ci]].edge_index[0].cpu().numpy(),
                        minlength=_N_CDS)

# Nhóm: mỗi KÝ HIỆU đột biến là một nhóm; mỗi cds thường là nhóm của chính nó.
_sym_list = sorted({str(s) for s in _pt_sym[_pt_ix]})
_sym_id = {s: i for i, s in enumerate(_sym_list)}
_n_sym = len(_sym_list)
_grp = np.arange(_N_CDS, dtype=np.int64) + _n_sym
_sym_det = np.zeros((max(_n_sym, 1), len(drugs)), dtype=bool)
for _j in _pt_ix:
    _gi = _sym_id[str(_pt_sym[_j])]
    _grp[_j] = _gi
    _sym_det[_gi] |= _cds_dc[_j]
_n_grp = _n_sym + _N_CDS

# ── TẬP GIẢ KHỚP TẦN SUẤT ────────────────────────────────────────────────
# Không có nó thì chỉ số trên vô nghĩa: một nút có 300 mẫu mang bao giờ cũng
# gom được nhiều khối lượng hơn nút có 5 mẫu, bất kể nó có phải cơ chế hay
# không. Tập giả trả lời "một tập nút KHÔNG phải yếu tố kháng, nhưng phổ biến
# y hệt, thì được bao nhiêu?". Hiệu số giữa hai cái mới là phần quy cho cơ chế.
#
# Khớp theo bậc của CHÍNH nhánh đang chạy: nhánh 'allele' có nhiều nút bậc
# thấp hơn, nên tập giả của nó cũng phải gồm nhiều nút bậc thấp. Khớp theo tập
# xác định chung sẽ thiên vị một nhánh.
#
# GIỚI HẠN PHẢI NÓI: đây là null khớp TẦN SUẤT, chưa phải null khớp DÒNG PHÁT
# SINH. Nó loại được "nút phổ biến thì được nhiều điểm", chưa loại được "nút
# này là chỉ dấu của ST131". Cái sau là D2 và cần phân bố ST của từng nút.
def _match_by_degree(det, d):
    cand = np.flatnonzero((_deg > 0) & (_pt_sym == "") & (~_cds_dc[:, d]))
    if cand.size == 0 or det.size == 0:
        return np.empty(0, dtype=np.int64)
    cand = cand[np.argsort(_deg[cand], kind="stable")]
    cdeg = _deg[cand]
    used = np.zeros(cand.size, dtype=bool)
    out = []
    # xử lý bậc LỚN trước: nút hiếm dễ tìm bạn thay thế, nút phổ biến thì không
    for g in sorted(_deg[det].tolist(), reverse=True):
        k = int(np.searchsorted(cdeg, g))
        lo, hi, pick = k - 1, k, -1
        while lo >= 0 or hi < cand.size:
            dl = g - cdeg[lo] if lo >= 0 else None
            dh = cdeg[hi] - g if hi < cand.size else None
            if dh is None or (dl is not None and dl <= dh):
                if not used[lo]:
                    pick = lo
                lo -= 1
            else:
                if not used[hi]:
                    pick = hi
                hi += 1
            if pick >= 0:
                break
        if pick >= 0:
            used[pick] = True
            out.append(int(cand[pick]))
    return np.array(out, dtype=np.int64)

# ── NULL THỨ HAI: KHỚP CẢ PHÂN BỐ DÒNG PHÁT SINH ─────────────────────────
# Null khớp bậc loại được "nút phổ biến thì gom nhiều điểm". Nó KHÔNG loại
# được "nút này là chỉ dấu của ST131" — và trong một cohort có cấu trúc dòng
# mạnh thì hai thứ đó đi cùng nhau, nên null khớp bậc là null YẾU: hiệu số
# lớn mà nó cho ra tương thích với cả hai giả thuyết bài muốn phân biệt.
#
# Null này chặt hơn: với mỗi nút curate, tìm nút không-phải-yếu-tố-kháng có
# (a) bậc gần nhất và (b) PHÂN BỐ ST CỦA NGƯỜI MANG gần nhất theo cosine.
# Một nút vượt được null này thì phần bằng chứng của nó không giải thích được
# chỉ bằng "nó xuất hiện ở đúng những dòng đó".
_st_of_sample = data["sample"].clade.cpu().numpy()
_N_ST = int(_st_of_sample.max()) + 1

def _st_profile(nodes):
    # -> ma trận [n_node, n_ST] chuẩn hoá L2: đếm ST của các mẫu mang nút đó
    P = np.zeros((len(nodes), _N_ST), dtype=np.float32)
    row = {int(j): r for r, j in enumerate(nodes)}
    for _ci, _rel in enumerate(_REL):
        if CHANNELS[_ci] in _BGCH or _rel not in data.edge_types:
            continue
        _ei = data[_rel].edge_index.cpu().numpy()
        for _c, _s in zip(_ei[0], _ei[1]):
            r = row.get(int(_c))
            if r is not None:
                P[r, _st_of_sample[_s]] += 1.0
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)
    return P

def _match_by_degree_and_lineage(det, d):
    cand = np.flatnonzero((_deg > 0) & (_pt_sym == "") & (~_cds_dc[:, d]))
    if cand.size == 0 or det.size == 0:
        return np.empty(0, dtype=np.int64)
    # Giới hạn ứng viên theo bậc TRƯỚC, để không phải dựng hồ sơ ST cho 178k
    # nút — dựng hồ sơ là phép quét toàn bộ cạnh bằng chứng.
    _lo, _hi = _deg[det].min(), _deg[det].max()
    band = cand[(_deg[cand] >= max(_lo * 0.5, 1)) & (_deg[cand] <= _hi * 2 + 5)]
    if band.size < max(det.size, 50):
        band = cand[np.argsort(np.abs(_deg[cand] - float(_deg[det].mean())))
                    [: max(2000, det.size * 20)]]
    Pd = _st_profile(det)
    Pc = _st_profile(band)
    S = Pd @ Pc.T
    used = np.zeros(band.size, dtype=bool)
    out = []
    for r in np.argsort(-_deg[det]):          # nút phổ biến được chọn trước
        for j in np.argsort(-S[r]):
            if not used[j]:
                used[j] = True
                out.append(int(band[j]))
                break
    return np.array(out, dtype=np.int64)

_decoy, _decoy_lin = {}, {}
for _d in range(len(drugs)):
    _det_d = (_pt_ix[_cds_dc[_pt_ix, _d]] if _pt_ix.size
              else np.empty(0, dtype=np.int64))
    _decoy[_d] = _match_by_degree(_det_d, _d)
    _decoy_lin[_d] = _match_by_degree_and_lineage(_det_d, _d)

# ── NULL PHÂN TÁN: nếu khối lượng CHỈ theo tần suất thì nút hiệu dụng bằng bao nhiêu? ──
# ĐÂY LÀ PHÉP ĐO QUYẾT ĐỊNH XEM PHÁT HIỆN D1 CÓ NỘI DUNG HAY KHÔNG.
#
# Chia 21 ký hiệu thành 117 nút allele thì nút hiệu dụng TẤT NHIÊN tăng. Câu
# hỏi duy nhất đáng hỏi là: tăng ĐÚNG BẰNG số học, hay mô hình có tập trung
# khối lượng hơn (hoặc tán ra hơn) so với mức số học đó?
#
# Null: rải khối lượng của mỗi nút TỈ LỆ VỚI SỐ MẪU MANG nó, rồi tính cùng
# công thức exp(entropy). Không cần huấn luyện gì — đây là hằng số của đồ thị.
#
#   quan sát ≈ null  -> phân tán là HỆ QUẢ CẤU TRÚC của biểu diễn mức allele.
#                       Vẫn báo cáo được, nhưng phải gọi đúng tên: một hệ quả
#                       tất yếu được ĐỊNH LƯỢNG, không phải một phát hiện về
#                       hành vi của mô hình.
#   quan sát < null  -> mô hình TẬP TRUNG được khối lượng hơn mức tần suất.
#                       Đó mới là phát hiện về mô hình.
#   quan sát > null  -> mô hình tán ra còn tệ hơn tần suất.
#
# Cả ba đáp án đều đăng được. Không chạy phép này mới là không đăng được.
_neff_null = {}
for _d, _nm in enumerate(drugs):
    _det = _pt_ix[_cds_dc[_pt_ix, _d]] if _pt_ix.size else np.empty(0, int)
    if _det.size == 0:
        _neff_null[_nm] = 0.0
        continue
    _w = _deg[_det].astype(float)
    if _w.sum() <= 0:
        _neff_null[_nm] = 0.0
        continue
    _q = _w / _w.sum()
    _q = _q[_q > 0]
    _neff_null[_nm] = float(np.exp(-(_q * np.log(_q)).sum()))

_nd = {drugs[_d]: int(_cds_dc[_pt_ix, _d].sum()) if _pt_ix.size else 0
       for _d in range(len(drugs))}
print(f"D1: {_pt_ix.size:,} nút đột biến curate trên {_n_sym} ký hiệu "
      f"(POINT_POOLING = {globals().get('POINT_POOLING', '?')!r})")
print("  nút hợp lý theo thuốc: "
      + ", ".join(f"{k}:{v}" for k, v in _nd.items() if v))

# ── THUỐC TIÊU ĐIỂM — ĐỪNG LẤY TRUNG BÌNH TOÀN BẢNG ──────────────────────
# Trên cohort E. coli này chỉ 3 thuốc có nút đột biến curate, và hai trong ba
# (AMP, AMX) chỉ có 3 nút mỗi thuốc, gần như không nhận khối lượng nào. Lấy
# trung bình ba thuốc thì con số CIP bị CHIA BA: 82% thành 27%. Con số 27% đó
# không mô tả thuốc nào cả và không được đưa vào bài.
#
# Thuốc tiêu điểm chọn theo SỐ NÚT CURATE, tức theo cấu hình chứ không theo
# kết quả — nên nó giống hệt nhau ở mọi nhánh và không phải là chọn sau khi
# nhìn số. Cell 4g2 kiểm lại điều đó trước khi so.
D1_FOCUS = max(_nd, key=lambda k: (_nd[k], k)) if any(_nd.values()) else None
if D1_FOCUS:
    _share = _nd[D1_FOCUS] / max(sum(_nd.values()), 1)
    print(f"  thuốc tiêu điểm: {D1_FOCUS} ({_nd[D1_FOCUS]} nút, {_share:.0%} "
          "tổng số nút curate) — mọi kết luận D1 báo cáo theo thuốc này")
    print(f"  nút hiệu dụng NẾU khối lượng chỉ theo tần suất (null cấu trúc): "
          f"{_neff_null.get(D1_FOCUS, 0):.2f}")
    print("    So con số quan sát được với con số này, KHÔNG so với nhánh kia.")
    print("    Bằng nhau = phân tán là số học của biểu diễn; thấp hơn = mô hình")
    print("    thật sự tập trung được khối lượng.")
    if sum(1 for v in _nd.values() if v) < 3:
        print(f"  ! chỉ {sum(1 for v in _nd.values() if v)} thuốc có nút curate "
              "— D1 là thí nghiệm MỘT THUỐC trên cohort này, viết bài cho đúng")
_bad_null = [drugs[_d] for _d in range(len(drugs))
             if _nd[drugs[_d]] and _decoy[_d].size < _nd[drugs[_d]]]
if _bad_null:
    print(f"  ! tập giả thiếu nút cho: {', '.join(_bad_null)} — null sẽ thấp "
          "giả tạo ở các thuốc đó, đọc hiệu số cẩn thận")

def point_attr(o):
    """-> (khối_lượng, null, số_nút_hiệu_dụng, hạng, recall@50, phần_nút_lớn_nhất).

    Mỗi cái là dict theo thuốc. 'khối_lượng' dùng CÙNG mẫu số với hợp lý cơ
    chế (tổng mọi kênh, kể cả nền) nên hai chỉ số đọc được cạnh nhau.
    """
    D = len(drugs)
    mass = np.zeros((_N_CDS, D), dtype=np.float64)
    tot = np.zeros(D)
    for ch, (ei, evv, _) in o["detail"].items():
        if ei.numel() == 0:
            continue
        V = evv.detach().cpu().numpy().astype(np.float64)
        tot += V.sum(0)
        if ch in _BGCH:
            continue                     # vào mẫu số, không vào tử số
        e0 = ei[0].cpu().numpy()
        for d in range(D):
            mass[:, d] += np.bincount(e0, weights=V[:, d], minlength=_N_CDS)
    tot = np.maximum(tot, 1e-12)
    pm, pn, ne, rk, rc, t1, pl2 = {}, {}, {}, {}, {}, {}, {}
    for d, nm in enumerate(drugs):
        det = _pt_ix[_cds_dc[_pt_ix, d]] if _pt_ix.size else np.empty(0, int)
        dec = _decoy[d]
        dcl = _decoy_lin.get(d, np.empty(0, int))
        pm[nm] = float(mass[det, d].sum() / tot[d]) if det.size else 0.0
        pn[nm] = float(mass[dec, d].sum() / tot[d]) if dec.size else 0.0
        pl2[nm] = float(mass[dcl, d].sum() / tot[d]) if dcl.size else 0.0
        w = mass[det, d] if det.size else np.zeros(0)
        sw = w.sum()
        if sw > 0:
            p = w / sw
            # PHẦN CỦA NÚT LỚN NHẤT. Đây là đại lượng nói thẳng "một nút đơn lẻ
            # có nhìn thấy được không" — thứ mà Grad-CAM, SHAP top-k và mọi
            # bảng quy kết trong văn liệu thực sự đọc. Tổng khối lượng có thể
            # được bảo toàn hoàn toàn trong khi con số này sụp: đó chính là
            # cách một yếu tố kháng biến mất khỏi bảng xếp hạng dù mô hình vẫn
            # dùng nó.
            t1[nm] = float(p.max())
            p = p[p > 0]
            ne[nm] = float(np.exp(-(p * np.log(p)).sum()))
        else:
            ne[nm] = 0.0
            t1[nm] = 0.0
        dg = np.flatnonzero(_sym_det[:, d]) if _n_sym else np.empty(0, int)
        if dg.size:
            g = np.bincount(_grp, weights=mass[:, d], minlength=_n_grp)
            order = np.argsort(-g, kind="stable")
            pos = np.empty(_n_grp, dtype=np.int64)
            pos[order] = np.arange(_n_grp)
            rk[nm] = int(pos[dg].min()) + 1
            rc[nm] = float((pos[dg] < 50).mean())
        else:
            rk[nm], rc[nm] = 0, 0.0
    return pm, pn, ne, rk, rc, t1, pl2

def mech_breakdown(o):
    """-> (hợp_lý, sai_lớp, nền, kênh_lớn_nhất), mỗi cái là dict theo thuốc."""
    D = len(drugs)
    ok, bad, bg = np.zeros(D), np.zeros(D), np.zeros(D)
    chan = {}
    for ch, (ei, evv, _) in o["detail"].items():
        if ei.numel() == 0:
            continue
        V = evv.detach().cpu().numpy()            # [E, D]
        chan[ch] = V.sum(0)
        if ch in ("background", "unknown"):
            bg += V.sum(0)
            continue
        P = _cds_dc[ei[0].cpu().numpy()]          # [E, D] bool
        ok  += (V * P).sum(0)
        bad += (V * (~P)).sum(0)
    s = np.maximum(ok + bad + bg, 1e-12)
    top = {nm: (max(chan, key=lambda c: chan[c][d]) if chan else "")
           for d, nm in enumerate(drugs)}
    return ({nm: float(ok[d] / s[d])  for d, nm in enumerate(drugs)},
            {nm: float(bad[d] / s[d]) for d, nm in enumerate(drugs)},
            {nm: float(bg[d] / s[d])  for d, nm in enumerate(drugs)},
            top)

def rank_collapse(mat):
    """-> (phổ phương sai theo thành phần, tương quan hồ sơ kênh thấp nhất).

    Cell 4h gọi lại đúng hàm này. Hai bản sao của cùng công thức là cách chắc
    chắn nhất để hai chỗ báo hai con số khác nhau sau vài lần sửa.
    """
    P = mat.T
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    sv = np.linalg.svd(P - P.mean(0), compute_uv=False)
    frac = sv**2 / max((sv**2).sum(), 1e-12)
    if len(drugs) < 2:
        return frac, float("nan")
    K = np.corrcoef(P)
    lo = min(K[i, j] for i in range(len(drugs)) for j in range(i + 1, len(drugs)))
    return frac, float(lo)

def make_split(seed):
    """Chia lại validation theo ST với seed khác. train_pool và test giữ nguyên."""
    sts_ = np.random.default_rng(seed).permutation(np.unique(clade[pool]))
    vs = set(sts_[: max(1, len(sts_) // 5)].tolist())
    vm = torch.zeros(n, dtype=torch.bool)
    vm[[i for i in pool if clade[i] in vs]] = True
    return (train_pool & ~vm).to(device), vm.to(device)

# ═══ VÒNG LẶP SEED ═══════════════════════════════════════════════════════
# Dự đoán test theo từng seed, để cell 4g3 bootstrap được trên PHÂN LẬP thay
# vì chỉ trên seed. Không có cái này thì mọi KTC trong bài đo nhiễu khởi tạo.
seed_preds = []
runs, _state0, _split0 = [], None, None
for _si, _s in enumerate(SEEDS):
    _t0 = time.time()
    tr_m, va_m = make_split(_s)
    torch.manual_seed(_s)
    np.random.seed(_s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_s)
    _m = build_model()
    print()
    print("=" * 74)
    print(f"SEED {_s}   ({_si + 1}/{len(SEEDS)})   ·   train {int(tr_m.sum()):,} mẫu"
          f" / val {int(va_m.sum()):,} mẫu / {len(set(clade[va_m.cpu().numpy()]))} ST val")
    _best = train_model(_m, data, tr_m, va_m, drugs=drugs, epochs=_A.epochs, lr=5e-3,
                        l1=1e-3, patience=_A.patience, log_every=50 if _si == 0 else 250)
    # Bảng TEST đầy đủ chỉ in ở seed đầu; các seed sau lấy số im lặng.
    score(_m, data, test_mask, drugs,
          "TEST — seed 0 (chưa từng dùng để chọn mô hình)" if _si == 0 else "")
    _bal, _auc = dict(score.per_drug), dict(score.auc)
    seed_preds.append({
        "seed": _s,
        "idx": score.idx.copy(),
        "idx_pos": {int(v): k for k, v in enumerate(score.idx)},
        "true": score.y_true.copy(),
        "pred": score.y_pred.copy(),
        "p_R": score.p_R.copy(),
    })
    _m.eval()
    with torch.no_grad():
        _o = _m(data)
        _pl, _wr, _bgd, _tc = mech_breakdown(_o)
        _pm, _pn, _ne, _rk, _rc, _t1, _pl2 = point_attr(_o)
        _mat = _o["contrib"].mean(0).cpu().numpy()
    _frac, _lo = rank_collapse(_mat)
    _pc1 = float(_frac[0])
    del _o
    _live = [k for k in drugs if _nd.get(k)]      # thuốc CÓ nút đột biến curate
    runs.append({
        "seed": _s, "val_nll": float(_best),
        "bal": _bal, "auc": {k: [float(a), float(b)] for k, (a, b) in _auc.items()},
        "plaus": _pl, "wrong": _wr, "bg": _bgd,
        "pc1": _pc1, "min_corr": _lo,
        "pmass": _pm, "pmass_null": _pn, "neff": _ne, "rank1": _rk, "rec50": _rc,
        "top1": _t1, "null_lineage": _pl2,
        "mean_bal":   float(np.nanmean(list(_bal.values()))),
        "mean_roc":   float(np.nanmean([a for a, _ in _auc.values()])),
        "mean_pr":    float(np.nanmean([b for _, b in _auc.values()])),
        "mean_plaus": float(np.mean(list(_pl.values()))),
        # TRUNG BÌNH CHỈ TRÊN THUỐC CÓ NÚT ĐỘT BIẾN CURATE. Gộp cả thuốc không
        # có nút nào (chúng luôn bằng 0) chỉ làm loãng hiệu số theo đúng một tỉ
        # lệ ở cả hai nhánh — vô hại cho dấu, nhưng làm độ lớn không đọc được.
        "mean_pmass": float(np.mean([_pm[k] for k in _live])) if _live else 0.0,
        "mean_null":  float(np.mean([_pn[k] for k in _live])) if _live else 0.0,
        "mean_lift":  float(np.mean([_pm[k] - _pn[k] for k in _live])) if _live else 0.0,
        "mean_neff":  float(np.mean([_ne[k] for k in _live])) if _live else 0.0,
        # Chỉ số D1 ĐƯỢC BÁO CÁO: trên thuốc tiêu điểm, không lấy trung bình.
        "focus":       D1_FOCUS,
        "pmass_focus": float(_pm[D1_FOCUS]) if D1_FOCUS else 0.0,
        "lift_focus":  float(_pm[D1_FOCUS] - _pn[D1_FOCUS]) if D1_FOCUS else 0.0,
        "neff_focus":  float(_ne[D1_FOCUS]) if D1_FOCUS else 0.0,
        "top1_focus":  float(_t1[D1_FOCUS]) if D1_FOCUS else 0.0,
        "rank_focus":  int(_rk[D1_FOCUS]) if D1_FOCUS else 0,
        # công sức huấn luyện — cell 4g2 đòi hai nhánh phải tương đương
        "stop_epoch": int(getattr(train_model, "stop_epoch", -1)),
        "hit_cap":    bool(getattr(train_model, "hit_cap", False)),
        "undertrained": bool(getattr(train_model, "still_moving", False)),
        "secs": time.time() - _t0,
    })
    _r = runs[-1]
    print(f"  -> seed {_s}: bal-acc TB {_r['mean_bal']:.4f} · "
          f"AUC-ROC {_r['mean_roc']:.4f} · hợp lý {_r['mean_plaus']:.1%} · "
          f"{_r['secs'] / 60:.1f} phút")
    print(f"     D1 [{_r['focus']}]: khối lượng {_r['pmass_focus']:.2%} "
          f"(null {_r['pmass_focus'] - _r['lift_focus']:.2%}, "
          f"hiệu {_r['lift_focus']:+.2%}) · {_r['neff_focus']:.1f} nút hiệu dụng "
          f"· nút lớn nhất {_r['top1_focus']:.1%} "
          f"· hạng {_r['rank_focus']} · dừng ở epoch {_r['stop_epoch']}")
    if _si == 0:
        _state0 = {k: v.detach().cpu().clone() for k, v in _m.state_dict().items()}
        _split0 = (tr_m, va_m)
        print(f"  (ước tính tổng cho {len(SEEDS)} seed: "
              f"~{_r['secs'] * len(SEEDS) / 60:.0f} phút)")
    del _m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ═══ TỔNG HỢP ════════════════════════════════════════════════════════════
def _ms(v):
    v = np.asarray(list(v), dtype=float)
    return (float(np.nanmean(v)),
            float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else 0.0)

print()
print("=" * 74)
print(f"TỔNG HỢP {len(SEEDS)} SEED   ·   cấu hình '{RUN_TAG}'")
print(f"  {'thuốc':<8}{'bal-acc':>9}{'±sd':>8}{'min':>8}{'max':>8}"
      f"{'AUC-ROC':>10}{'AUC-PR':>9}{'hợp lý':>10}{'±sd':>8}")
test_bal, test_bal_sd = {}, {}
for _nm in drugs:
    _v = [r["bal"].get(_nm, float("nan")) for r in runs]
    if not np.isfinite(_v).any():
        continue
    _mu, _sd = _ms(_v)
    test_bal[_nm], test_bal_sd[_nm] = _mu, _sd
    _rr, _ = _ms([r["auc"].get(_nm, [float("nan")] * 2)[0] for r in runs])
    _pp, _ = _ms([r["auc"].get(_nm, [float("nan")] * 2)[1] for r in runs])
    _pl_mu, _pl_sd = _ms([r["plaus"].get(_nm, float("nan")) for r in runs])
    print(f"  {_nm:<8}{_mu:>9.3f}{_sd:>8.3f}{np.nanmin(_v):>8.3f}{np.nanmax(_v):>8.3f}"
          f"{_rr:>10.3f}{_pp:>9.3f}{_pl_mu:>10.1%}{_pl_sd:>8.1%}")

_rb = [r["mean_bal"] for r in runs]
_rp = [r["mean_plaus"] for r in runs]
_mb, _sb = _ms(_rb)
_mp, _sp = _ms(_rp)
_mpc, _spc = _ms([r["pc1"] for r in runs])
_mlo, _slo = _ms([r["min_corr"] for r in runs])
print()
print("  bal-acc TB theo từng seed : " + "  ".join(f"{x:.4f}" for x in _rb))
print(f"    -> {_mb:.4f} ± {_sb:.4f}   (khoảng {min(_rb):.4f}–{max(_rb):.4f})")
print("  hợp lý cơ chế theo seed   : " + "  ".join(f"{x:.1%}" for x in _rp))
print(f"    -> {_mp:.1%} ± {_sp:.1%}")
print(f"  thành phần 1 của hồ sơ kênh: {_mpc:.3f} ± {_spc:.3f}")
print(f"  tương quan cặp thấp nhất   : {_mlo:.3f} ± {_slo:.3f}")

# ── BẢNG D1 ──────────────────────────────────────────────────────────────
_live = [k for k in drugs if _nd.get(k)]
if _live:
    print()
    print(f"  D1 — QUY KẾT TRÊN ĐỘT BIẾN ĐÃ CURATE   ·   POINT_POOLING = "
          f"{globals().get('POINT_POOLING', '?')!r}")
    print(f"  {'thuốc':<8}{'khối lượng':>12}{'±sd':>8}{'null':>9}{'hiệu':>9}"
          f"{'null dòng':>10}{'nút h.dụng':>12}{'null':>8}"
          f"{'nút lớn nhất':>12}{'hạng':>6}{'rec@50':>7}")
    for _nm in _live:
        _a, _asd = _ms([r["pmass"].get(_nm, 0.0) for r in runs])
        _b, _ = _ms([r["pmass_null"].get(_nm, 0.0) for r in runs])
        _e, _ = _ms([r["neff"].get(_nm, 0.0) for r in runs])
        _k1, _ = _ms([r["rank1"].get(_nm, 0) for r in runs])
        _c5, _ = _ms([r["rec50"].get(_nm, 0.0) for r in runs])
        _tp, _ = _ms([r["top1"].get(_nm, 0.0) for r in runs])
        _nl, _ = _ms([r.get("null_lineage", {}).get(_nm, 0.0) for r in runs])
        _nn = _neff_null.get(_nm, 0.0)
        print(f"  {_nm:<8}{_a:>11.2%}{_asd:>8.2%}{_b:>9.2%}{_a - _b:>+9.2%}"
              f"{_nl:>10.2%}{_e:>12.1f}{_nn:>8.1f}{_tp:>12.1%}{_k1:>6.0f}"
              f"{_c5:>7.0%}")
    _ml, _sl = _ms([r["lift_focus"] for r in runs])
    _mn, _ = _ms([r["neff_focus"] for r in runs])
    _mnl, _ = _ms([r["pmass"].get(D1_FOCUS, 0.0)
                    - r.get("null_lineage", {}).get(D1_FOCUS, 0.0) for r in runs])
    print(f"  hiệu so NULL KHỚP DÒNG PHÁT SINH: {_mnl:+.2%}"
          "   <- null chặt hơn, đây là con số nên trích")
    print(f"  CHỈ SỐ D1 BÁO CÁO — thuốc {D1_FOCUS}: hiệu {_ml:+.2%} ± {_sl:.2%}"
          f"  ·  nút hiệu dụng {_mn:.1f} (null cấu trúc "
          f"{_neff_null.get(D1_FOCUS, 0):.1f}, tỉ lệ "
          f"{_mn / max(_neff_null.get(D1_FOCUS, 0), 1e-9):.2f})")
    _mlall, _ = _ms([r["mean_lift"] for r in runs])
    print(f"  (trung bình {len(_live)} thuốc = {_mlall:+.2%} — KHÔNG báo cáo con "
          f"số này: nó chia con số {D1_FOCUS} cho {len(_live)} và không mô tả")
    print("   thuốc nào cả. Để đây chỉ để đối chiếu với bản cũ.)")
    # công sức huấn luyện
    _se = [r["stop_epoch"] for r in runs]
    _nu = sum(1 for r in runs if r["undertrained"])
    _nc = sum(1 for r in runs if r["hit_cap"])
    print(f"  huấn luyện: dừng ở epoch {int(np.mean(_se))} TB "
          f"(khoảng {min(_se)}–{max(_se)})"
          + (f" · {_nc} seed CHẠM TRẦN epochs" if _nc else "")
          + (f" · {_nu} seed THIẾU HUẤN LUYỆN" if _nu else " · không seed nào thiếu"))
    if _nc:
        print("    ! seed chạm trần nghĩa là early stopping chưa kịp kích hoạt.")
        print("      Tăng `epochs` rồi chạy LẠI CẢ HAI nhánh — so một nhánh đã")
        print("      hội tụ với một nhánh bị cắt ngang là so hai thứ khác nhau.")
    print("  CÁCH ĐỌC:")
    print("    'khối lượng' = phần bằng chứng rơi vào nút đột biến curate, cộng")
    print("       lại theo ký hiệu, cùng mẫu số với 'hợp lý cơ chế'.")
    print("    'null' = tập nút KHÔNG phải yếu tố kháng, khớp bậc. Chỉ HIỆU SỐ")
    print("       mới quy được cho cơ chế; con số thô còn chứa phần phổ biến.")
    print("    'nút hiệu dụng' = exp(entropy) của khối lượng trên các nút. Đây")
    print("       là số đo PHÂN MẢNH: gần số ký hiệu là gọn, lớn hơn nhiều là")
    print("       bằng chứng đang tán ra. So con số này giữa hai nhánh trước.")
    print("    'hạng' = thứ hạng của ký hiệu tốt nhất trong toàn bộ nhóm bằng")
    print("       chứng. Hạng tụt mà khối lượng giữ nguyên nghĩa là nút khác")
    print("       chen lên trên, không phải nút đột biến yếu đi.")
else:
    print()
    print("  ! D1: không thuốc nào có nút đột biến curate — chỉ số D1 vô nghĩa")
    print("    ở lần chạy này. Kiểm tra cell 4d2 có dựng được nút POINT:: không.")

print()
print("  CÁCH ĐỌC — đây là mục đích của cả cell này:")
print(f"    sd của bal-acc TB giữa các seed = {_sb:.4f}")
print(f"    hai cấu hình chênh nhau dưới {_sb:.4f} thì KHÔNG phân biệt được;")
print(f"    chênh trên {2 * _sb:.4f} mới đáng gọi là khác nhau khi so RỜI RẠC.")
print("    (So GHÉP CẶP ở cell 4g2 nhạy hơn nhiều — dùng cái đó khi có đủ")
print("     hai file JSON, đừng dừng ở phép so rời rạc này.)")
if _sb > 0.012:
    print()
    print(f"    ! sd {_sb:.4f} LỚN HƠN mọi chênh lệch đã báo cáo giữa các cấu")
    print("      hình (+0,005 cho DROP_BACKGROUND, +0,011 cho MUTATION_MODE).")
    print("      Nghĩa là những so sánh đó không có nội dung về hiệu năng;")
    print("      chỉ phần 'hợp lý cơ chế' của chúng còn đứng được.")

# ── ghi ra file để cell 4g2 so hai cấu hình ──────────────────────────────
# ══ BẢNG KẾT QUẢ RA CSV ══════════════════════════════════════════════════
# Mọi con số đi vào bài báo nằm trong bốn bảng dưới. Không gõ tay lại từ màn
# hình: đó là chỗ con số sai.

# BẢNG 6 — PHÂN RÃ: sàn dòng phát sinh so với mô hình đầy đủ. Đây là bảng
# chịu lực của mục tiêu "tách phần cơ chế khỏi phần cấu trúc quần thể".
emit_csv("t6_decomposition", [
    {"drug": nm,
     "bal_acc_ST_only": _r4(globals().get("base_st", {}).get(nm, float("nan"))),
     "bal_acc_kNN_accessory": _r4(globals().get("base_knn", {})
                                  .get(nm, float("nan"))),
     "bal_acc_GNN": _r4(test_bal.get(nm, float("nan"))),
     "bal_acc_GNN_sd": _r4(test_bal_sd.get(nm, float("nan"))),
     "gain_over_kNN": _r4(test_bal.get(nm, float("nan"))
                          - globals().get("base_knn", {}).get(nm, float("nan"))),
     "gain_over_ST": _r4(test_bal.get(nm, float("nan"))
                         - globals().get("base_st", {}).get(nm, float("nan")))}
    for nm in drugs if nm in test_bal], tagged=True)

# BẢNG 7 — hiệu năng theo thuốc, trung bình ± sd qua các seed
emit_csv("t7_perdrug", [
    {"drug": nm,
     "bal_acc": _r4(test_bal[nm]), "bal_acc_sd": _r4(test_bal_sd[nm]),
     "bal_acc_min": _r4(min(r["bal"][nm] for r in runs if nm in r["bal"])),
     "bal_acc_max": _r4(max(r["bal"][nm] for r in runs if nm in r["bal"])),
     "auc_roc": _r4(_ms([r["auc"].get(nm, [float("nan")] * 2)[0]
                         for r in runs])[0]),
     "auc_pr": _r4(_ms([r["auc"].get(nm, [float("nan")] * 2)[1]
                        for r in runs])[0]),
     "mech_plausibility": _r4(_ms([r["plaus"].get(nm, float("nan"))
                                   for r in runs])[0]),
     "mech_plausibility_sd": _r4(_ms([r["plaus"].get(nm, float("nan"))
                                      for r in runs])[1]),
     "n_curated_point_nodes": _nd.get(nm, 0)}
    for nm in drugs if nm in test_bal], tagged=True)

# BẢNG 8 — một dòng mỗi seed. Đây là bảng cho phép người khác tính lại mọi
# khoảng tin cậy trong bài mà không cần chạy lại mô hình.
emit_csv("t8_seeds", [
    {"seed": r["seed"], "run_tag": RUN_TAG,
     "point_pooling": _cfg.get("POINT_POOLING"),
     "mutation_mode": _cfg.get("MUTATION_MODE"),
     "mean_bal": _r4(r["mean_bal"]), "mean_roc": _r4(r["mean_roc"]),
     "mean_pr": _r4(r["mean_pr"]), "mean_plaus": _r4(r["mean_plaus"]),
     "focus_drug": r["focus"], "pmass_focus": _r4(r["pmass_focus"]),
     "lift_focus": _r4(r["lift_focus"]), "neff_focus": _r4(r["neff_focus"]),
     "top1_focus": _r4(r["top1_focus"]),
     "rank_focus": r["rank_focus"],
     "val_nll": _r4(r["val_nll"]), "stop_epoch": r["stop_epoch"],
     "hit_cap": int(r["hit_cap"]), "undertrained": int(r["undertrained"]),
     "minutes": _r4(r["secs"] / 60)}
    for r in runs], tagged=True)

# BẢNG 9 — D1 theo thuốc, nhánh này. Cell 4g2 ghép hai nhánh lại.
emit_csv("t9_d1", [
    {"drug": nm, "point_pooling": _cfg.get("POINT_POOLING"),
     "n_curated_nodes": _nd.get(nm, 0),
     "is_focus": int(nm == D1_FOCUS),
     "attr_mass": _r4(_ms([r["pmass"].get(nm, 0.0) for r in runs])[0]),
     "attr_mass_sd": _r4(_ms([r["pmass"].get(nm, 0.0) for r in runs])[1]),
     "null_degree": _r4(_ms([r["pmass_null"].get(nm, 0.0) for r in runs])[0]),
     "null_degree_and_lineage": _r4(_ms([r.get("null_lineage", {}).get(nm, 0.0)
                                         for r in runs])[0]),
     "lift_vs_lineage_null": _r4(_ms([r["pmass"].get(nm, 0.0)
                                      - r.get("null_lineage", {}).get(nm, 0.0)
                                      for r in runs])[0]),
     "lift": _r4(_ms([r["pmass"].get(nm, 0.0) - r["pmass_null"].get(nm, 0.0)
                      for r in runs])[0]),
     "n_effective_nodes": _r4(_ms([r["neff"].get(nm, 0.0) for r in runs])[0]),
     "n_eff_prevalence_null": _r4(_neff_null.get(nm, 0.0)),
     "n_eff_vs_null": _r4(_ms([r["neff"].get(nm, 0.0) for r in runs])[0]
                          / max(_neff_null.get(nm, 0.0), 1e-9)),
     "top1_node_share": _r4(_ms([r["top1"].get(nm, 0.0) for r in runs])[0]),
     "best_rank": _r4(_ms([r["rank1"].get(nm, 0) for r in runs])[0]),
     "recall_at_50": _r4(_ms([r["rec50"].get(nm, 0.0) for r in runs])[0])}
    for nm in drugs if _nd.get(nm)], tagged=True)

_payload = {"tag": RUN_TAG, "seeds": SEEDS, "drugs": list(drugs),
            "config": _cfg, "runs": runs,
            "mean_bal": _mb, "sd_bal": _sb, "mean_plaus": _mp, "sd_plaus": _sp}
with open(_fn, "w") as _f:
    json.dump(_payload, _f, indent=1, ensure_ascii=False)
print()
print(f"  đã ghi {_fn}  ({os.path.getsize(_fn) / 1024:.0f} KB)")
print(f"  cấu hình ghi kèm: {_cfg}")
print("  CHÉP FILE NÀY RA DRIVE nếu chạy trên Colab — hết phiên là mất.")

# ── dựng lại mô hình của seed đầu cho cell 4h ────────────────────────────
# Lấy seed ĐẦU TIÊN chứ không lấy seed tốt nhất: chọn theo kết quả test là
# chọn trên tập test, và bảng giải thích sẽ thiên về một lần chạy may mắn.
model = build_model()
model.load_state_dict({k: v.to(device) for k, v in _state0.items()})
model.eval()
train_mask, val_mask = _split0
print()
print(f"  cell 4h sẽ đọc mô hình của seed {SEEDS[0]} (chọn trước khi biết kết"
      f" quả, không phải seed tốt nhất).")

# ----------------------------------------------------------------------
# Cell 4g1b — ĐƯỜNG CƠ SỞ E: GRADIENT BOOSTING   (MỐC THAM CHIẾU HIỆU NĂNG)
#
# LÝ DO. kNN-Jaccard (cell 4f2/4f3) là một SÀN: nó chỉ biết "phân lập nào
# giống phân lập nào", nên khoảng cách phía trên nó đo phần KHÔNG quy được
# cho dòng vô tính. Nó KHÔNG trả lời được câu khác hẳn: 0,915 có tốt không?
# Nếu một mô hình phẳng mạnh trên cùng ma trận có-mặt/vắng-mặt cũng đạt
# ~0,91 mà không cần chút bộ máy giải thích nào, thì đóng góp của bài phải
# được phát biểu lại là "độ chính xác tương đương, kèm phân rã cơ chế kiểm
# toán được" — và nói trước điều đó tốt hơn là để phản biện phát hiện.
#
# Gradient boosting trên pan-genome presence/absence là đúng hướng đã công bố
# (moradigaravand2018), nên nó là mốc tham chiếu có thật, không phải người
# rơm.
#
# BA ĐIỀU KIỆN CÔNG BẰNG — thiếu một trong ba là mở đường cho phản biện
# "các anh không tinh chỉnh baseline":
#   1. CÙNG phép chia. Dùng chính make_split(seed), nên mỗi seed GBM và GNN
#      thấy đúng một tập train và một tập val. Tập test không đổi.
#   2. GBM ĐƯỢC tinh chỉnh. Lưới siêu tham số chọn trên VAL theo từng thuốc
#      từng seed — đúng như GNN dùng val cho early stopping và best_state.
#   3. GBM ĐƯỢC chọn ngưỡng. GNN học θ_d cho mỗi thuốc; nếu cố định GBM ở 0,5
#      thì ta đang so một mô hình có ngưỡng học được với một mô hình không có.
#      Ngưỡng cũng chọn trên val.
# Không chỗ nào chạm vào test ngoài lần dự đoán cuối.
#
# BIẾN THỂ. E_full dùng toàn bộ cột (gồm cả resistome) — đây là mốc so sánh
# với GNN, vì GNN cũng thấy resistome. E_noamr dùng tập cột đã loại resistome
# giống D2 của cell 4f3 — nó trả lời: GBM có phải cũng chỉ là một bộ so khớp
# dòng? Nếu E_full ≫ E_noamr thì GBM thật sự đọc gen kháng; nếu gần nhau thì
# nó cũng chỉ đang so khớp dòng như kNN.
#
# ĐỌC: so E_full với mean_bal của GNN theo từng seed (ghép cặp). Kết luận chỉ
# được phát biểu khi KTC t(4) không chứa 0 VÀ kiểm định dấu đạt sàn 0,0625.

print()
print("=" * 74)
print("ĐƯỜNG CƠ SỞ E — GRADIENT BOOSTING TRÊN MA TRẬN CÓ-MẶT/VẮNG-MẶT")
print("=" * 74)

GBM_ENABLE = True

# ── CELL NÀY CHẠY ĐỘC LẬP VỚI CELL 4g ────────────────────────────────────
# Cell 4g (vòng lặp seed) mất ~1 giờ vì nó huấn luyện 5 seed GNN. Phép so
# ghép cặp dưới đây chỉ cần MỘT thứ từ nó: bal-acc TB của từng seed. Nên cell
# này tự dựng lại `make_split` và `SEEDS`, rồi lấy `runs` theo thứ tự ưu tiên:
#
#   1. `runs` đang có trong bộ nhớ          (đã chạy cell 4g trong phiên này)
#   2. file seeds_<RUN_TAG>.json             (cell 4g của lần chạy trước ghi ra)
#   3. năm con số đọc từ output đã lưu       (dự phòng, in cảnh báo rõ)
#
# Nhờ vậy quy trình tối thiểu là: chạy cell 0..4f3, rồi chạy cell này. Bỏ 4g.
# Các biến cần có đều đến từ cell 4f trở về trước: pool, clade, n, train_pool,
# test_mask, drugs, data, bal_acc, emit_csv, _r4, MISSING, run_tag, CSV_DIR.

def _gbm_split(seed):
    """Bản sao của make_split ở cell 4g, trả về tensor CPU.

    Phải GIỐNG HỆT, nếu không phép so không còn là ghép cặp: cùng `seed` phải
    cho cùng tập validation mà GNN đã dùng. Chỉ khác ở chỗ không .to(device),
    vì cell này chỉ dùng numpy.
    """
    sts_ = np.random.default_rng(seed).permutation(np.unique(clade[pool]))
    vs = set(sts_[: max(1, len(sts_) // 5)].tolist())
    vm = torch.zeros(n, dtype=torch.bool)
    vm[[i for i in pool if clade[i] in vs]] = True
    tp = train_pool.cpu() if hasattr(train_pool, "cpu") else train_pool
    return (tp & ~vm), vm

if "SEEDS" not in globals():
    SEEDS = [0, 1, 2, 3, 4]
    print(f"  SEEDS chưa có (chưa chạy cell 4g) — dùng {SEEDS}")

# bal-acc TB từng seed của run1, đọc từ output đã lưu của cell 4g:
#   "bal-acc TB theo từng seed : 0.9137  0.9081  0.9181  0.9198  0.9010"
_GNN_FALLBACK_MEAN = [0.9137, 0.9081, 0.9181, 0.9198, 0.9010]
# bal-acc TB 5 seed theo từng thuốc, cùng nguồn (bảng "TỔNG HỢP 5 SEED"):
_GNN_FALLBACK_PERDRUG = {
    "CTZ": 0.899, "CTX": 0.947, "AMP": 0.970, "AMX": 0.927, "AMC": 0.756,
    "CXM": 0.817, "CET": 0.925, "GEN": 0.970, "TBM": 0.932, "TMP": 0.951,
    "CIP": 0.941,
}

def _resolve_runs():
    """-> (runs, nguồn). runs[i] cần có 'seed' và 'mean_bal'; 'bal' nếu có."""
    if "runs" in globals() and globals()["runs"]:
        return globals()["runs"], "bộ nhớ (cell 4g đã chạy trong phiên này)"
    import os as _os2
    import json as _json2
    _tag = globals().get("RUN_TAG") or run_tag()
    _p = _os2.path.join(CSV_DIR, f"seeds_{_tag}.json")
    if _os2.path.exists(_p):
        try:
            _r = _json2.load(open(_p))["runs"]
            if _r:
                return _r, f"{_p}"
        except Exception as _e:
            print(f"  ! đọc {_p} lỗi: {_e}")
    _r = [{"seed": s, "mean_bal": m,
           "bal": dict(_GNN_FALLBACK_PERDRUG)}
          for s, m in zip(SEEDS, _GNN_FALLBACK_MEAN)]
    return _r, "DỰ PHÒNG — năm con số đọc từ output đã lưu của run1"

runs, _runs_src = _resolve_runs()
print(f"  runs: {len(runs)} seed · nguồn: {_runs_src}")
if _runs_src.startswith("DỰ PHÒNG"):
    print("  ! bal-acc TB từng seed là SỐ THẬT, nên phép so ghép cặp vẫn đúng.")
    print("    Nhưng cột theo thuốc chỉ có TB 5 seed, không có từng seed, nên")
    print("    sd_GNN trong bảng sẽ bằng 0 — ĐỪNG báo cáo cột sd đó.")
if len(runs) != len(SEEDS):
    print(f"  ! runs có {len(runs)} seed nhưng SEEDS có {len(SEEDS)} — "
          f"phép so ghép cặp sẽ cắt theo số nhỏ hơn.")

# Lưới nhỏ nhưng thật: 3 cấu hình × 11 thuốc × 5 seed × 2 biến thể = 330 lần
# khớp. Trên 1.653 mẫu × ~47k cột nhị phân với backend hist, mỗi lần khớp vài
# giây. Muốn thăm dò trước thì để GBM_GRID một phần tử và GBM_VARIANTS = ("full",).
GBM_GRID = (
    {"n_estimators": 200, "learning_rate": 0.10, "num_leaves": 31},
    {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63},
    {"n_estimators": 100, "learning_rate": 0.20, "num_leaves": 15},
)
GBM_VARIANTS = ("full", "noamr")
GBM_THRESHOLDS = tuple(np.arange(0.20, 0.81, 0.05))

if not GBM_ENABLE:
    print("  GBM_ENABLE=False — bỏ qua.")
else:
    import math
    import scipy.sparse as sp

    # ── BACKEND ──────────────────────────────────────────────────────────
    # Thứ tự ưu tiên theo khả năng ăn ma trận thưa trực tiếp. sklearn
    # HistGradientBoosting là phương án cuối vì nó buộc phải dàn đặc
    # 1.653 × 47.281 float32 ≈ 313 MB.
    _GBM_BACKEND = None
    try:
        import xgboost as _xgb
        _GBM_BACKEND = "xgboost"
    except ImportError:
        try:
            import lightgbm as _lgb
            _GBM_BACKEND = "lightgbm"
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier as _HGB
            _GBM_BACKEND = "sklearn"
    print(f"  backend: {_GBM_BACKEND}")
    if _GBM_BACKEND == "sklearn":
        print("  ! sklearn HistGBM không nhận ma trận thưa — sẽ dàn đặc theo")
        print("    từng lát train/val/test. Cài xgboost hoặc lightgbm thì nhanh")
        print("    hơn nhiều: pip install xgboost")

    # max_bin=8: đặc trưng là NHỊ PHÂN, nên 256 bin mặc định chỉ tốn thời
    # gian dựng histogram mà không thêm độ phân giải nào. colsample 0.3 trên
    # 47k cột vẫn còn ~14k cột mỗi cây — dư cho dữ liệu 1,6k mẫu.
    def _make_clf(cfg, seed):
        if _GBM_BACKEND == "xgboost":
            return _xgb.XGBClassifier(
                tree_method="hist", max_bin=8, n_estimators=cfg["n_estimators"],
                learning_rate=cfg["learning_rate"],
                max_leaves=cfg["num_leaves"], max_depth=0, grow_policy="lossguide",
                reg_lambda=1.0, subsample=0.9, colsample_bytree=0.3,
                n_jobs=-1, random_state=seed, verbosity=0,
                eval_metric="logloss")
        if _GBM_BACKEND == "lightgbm":
            return _lgb.LGBMClassifier(
                n_estimators=cfg["n_estimators"], max_bin=8,
                learning_rate=cfg["learning_rate"],
                num_leaves=cfg["num_leaves"], reg_lambda=1.0,
                subsample=0.9, subsample_freq=1, colsample_bytree=0.3,
                n_jobs=-1, random_state=seed, verbose=-1)
        return _HGB(max_iter=cfg["n_estimators"],
                    learning_rate=cfg["learning_rate"],
                    max_leaf_nodes=cfg["num_leaves"],
                    l2_regularization=1.0, early_stopping=False,
                    random_state=seed)

    def _as_backend_matrix(m):
        return m.toarray() if _GBM_BACKEND == "sklearn" else m

    # ── MA TRẬN ĐẶC TRƯNG ────────────────────────────────────────────────
    # Dùng ĐÚNG full_presence mà cell 4f2/4f3 dùng, nên E và D so được với
    # nhau và với kNN trên cùng một không gian đặc trưng.
    _gr, _gk, _gns, _gnc = full_presence
    _GX = sp.csr_matrix((np.ones(len(_gr), dtype=np.float32), (_gr, _gk)),
                        shape=(_gns, _gnc))
    _GX.data[:] = 1.0
    print(f"  ma trận: {_gns:,} mẫu × {_gnc:,} cột · "
          f"{_GX.nnz:,} ô có mặt ({_GX.nnz / (_gns * _gnc):.2%})")

    # Tập cột loại resistome. Lấy lại _drop2 của cell 4f3 nếu còn, không thì
    # dựng lại — không dựa vào thứ tự chạy cell.
    if "_drop2" in globals() and len(globals()["_drop2"]):
        _gdrop = set(globals()["_drop2"])
    else:
        _ga = {c for c in cds if c in amr_of_cds or c in point_of_cds}
        _gaf = {fam_of[c] for c in _ga if c in fam_of}
        _gdrop = {j for j in range(_gnc) if j < len(cds) and cds[j] in _ga}
        _gdrop |= {j for j in range(_gnc)
                   if j < len(cds) and fam_of.get(cds[j]) in _gaf}
        del _ga, _gaf
    _gkeep_noamr = np.setdiff1d(np.arange(_gnc),
                                np.fromiter(_gdrop, dtype=np.int64,
                                            count=len(_gdrop)))
    print(f"  biến thể noamr: giữ {len(_gkeep_noamr):,}/{_gnc:,} cột "
          f"(loại {len(_gdrop):,})")

    _GX_var = {"full": _GX, "noamr": _GX[:, _gkeep_noamr]}
    _gy = data["sample"].y.cpu().numpy()
    _gte = test_mask.cpu().numpy().nonzero()[0]

    # ── MỘT THUỐC, MỘT SEED, MỘT BIẾN THỂ ────────────────────────────────
    def _gbm_one_drug(X, d, i_tr, i_va, i_te, seed):
        """-> (bal_acc test, cfg đã chọn, ngưỡng đã chọn, bal_acc val) hoặc None.

        Chọn cfg VÀ ngưỡng trên val. Trọng số mẫu nghịch tần suất lớp trên
        train, cùng ý đồ với class_weights của GNN: chỉ số là balanced
        accuracy, nên mất mát không trọng số sẽ được tối thiểu bằng cách
        luôn đoán lớp đa số.
        """
        def _slice(ix):
            lab = _gy[ix, d]
            ok = lab != MISSING
            return ix[ok], lab[ok]

        tr, ytr = _slice(i_tr)
        va, yva = _slice(i_va)
        te, yte = _slice(i_te)
        # Cần cả hai lớp ở train và val, nếu không thì không có gì để chọn.
        if len(tr) < 20 or len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2:
            return None
        if len(te) == 0 or len(np.unique(yte)) < 2:
            return None

        b_tr = (ytr == 2).astype(np.int8)
        n_pos, n_neg = int(b_tr.sum()), int((1 - b_tr).sum())
        if n_pos == 0 or n_neg == 0:
            return None
        w = np.where(b_tr == 1, 0.5 * len(b_tr) / n_pos,
                     0.5 * len(b_tr) / n_neg).astype(np.float32)

        Xtr = _as_backend_matrix(X[tr])
        Xva = _as_backend_matrix(X[va])
        Xte = _as_backend_matrix(X[te])

        best = None
        for cfg in GBM_GRID:
            clf = _make_clf(cfg, seed)
            clf.fit(Xtr, b_tr, sample_weight=w)
            p_va = clf.predict_proba(Xva)[:, 1]
            for th in GBM_THRESHOLDS:
                s = bal_acc(yva, np.where(p_va >= th, 2, 0))
                if best is None or s > best[0]:
                    best = (s, cfg, float(th), clf)
        s_va, cfg, th, clf = best
        p_te = clf.predict_proba(Xte)[:, 1]
        return (bal_acc(yte, np.where(p_te >= th, 2, 0)), cfg, th, s_va)

    # ── VÒNG LẶP SEED ────────────────────────────────────────────────────
    import time as _gtime
    _nfit = len(GBM_GRID) * len(drugs) * len(SEEDS) * len(GBM_VARIANTS)
    print(f"  {_nfit} lần khớp ({len(GBM_GRID)} cấu hình × {len(drugs)} thuốc "
          f"× {len(SEEDS)} seed × {len(GBM_VARIANTS)} biến thể)")
    print("  ước ~9s/lần khớp trên 2 lõi, nhanh hơn nhiều trên máy nhiều lõi.")
    gbm_runs = {v: [] for v in GBM_VARIANTS}
    _gchoice = []
    for _gsi, _gs in enumerate(SEEDS):
        _gt0 = _gtime.time()
        _tr_m, _va_m = _gbm_split(_gs)
        _itr = _tr_m.cpu().numpy().nonzero()[0]
        _iva = _va_m.cpu().numpy().nonzero()[0]
        print()
        print(f"  SEED {_gs}  ({_gsi + 1}/{len(SEEDS)})  ·  train "
              f"{len(_itr):,} · val {len(_iva):,} · test {len(_gte):,}")
        for _v in GBM_VARIANTS:
            _bal_v = {}
            for _d, _name in enumerate(drugs):
                _r = _gbm_one_drug(_GX_var[_v], _d, _itr, _iva, _gte, _gs)
                if _r is None:
                    continue
                _bal_v[_name] = _r[0]
                _gchoice.append({"seed": _gs, "variant": _v, "drug": _name,
                                 "bal_test": _r[0], "n_estimators": _r[1]["n_estimators"],
                                 "learning_rate": _r[1]["learning_rate"],
                                 "num_leaves": _r[1]["num_leaves"],
                                 "threshold": _r[2], "bal_val": _r[3]})
            gbm_runs[_v].append({"seed": _gs, "bal": _bal_v,
                                 "mean_bal": float(np.nanmean(list(_bal_v.values())))
                                 if _bal_v else float("nan")})
            print(f"    {_v:<7}bal-acc TB {gbm_runs[_v][-1]['mean_bal']:.3f}"
                  f"   ({len(_bal_v)}/{len(drugs)} thuốc)")
        print(f"    ({_gtime.time() - _gt0:.0f}s)")

    # ── BẢNG THEO THUỐC ──────────────────────────────────────────────────
    def _ms(v):
        v = [x for x in v if x == x]
        if not v:
            return float("nan"), float("nan")
        return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    print()
    print("  THEO THUỐC   (TB ± sd trên seed)")
    print(f"  {'thuốc':<8}{'GNN':>14}{'E_full':>14}{'E_noamr':>14}"
          f"{'kNN D2':>9}{'GNN−E':>9}")
    _rows_e = []
    for _name in drugs:
        _g, _gsd = _ms([r["bal"].get(_name, float("nan")) for r in runs])
        _f, _fsd = _ms([r["bal"].get(_name, float("nan"))
                        for r in gbm_runs.get("full", [])])
        _nn, _nnsd = _ms([r["bal"].get(_name, float("nan"))
                          for r in gbm_runs.get("noamr", [])])
        _k2 = base_d["D2_no_amr_family"].get(_name, float("nan")) \
            if "base_d" in globals() else float("nan")
        print(f"  {_name:<8}{_g:>8.3f}±{_gsd:<5.3f}{_f:>8.3f}±{_fsd:<5.3f}"
              f"{_nn:>8.3f}±{_nnsd:<5.3f}{_k2:>9.3f}{_g - _f:>+9.3f}")
        _rows_e.append({"drug": _name,
                        "bal_acc_GNN": _r4(_g), "sd_GNN": _r4(_gsd),
                        "bal_acc_GBM_full": _r4(_f), "sd_GBM_full": _r4(_fsd),
                        "bal_acc_GBM_noamr": _r4(_nn), "sd_GBM_noamr": _r4(_nnsd),
                        "bal_acc_kNN_no_amr_family": _r4(_k2),
                        "diff_GNN_minus_GBM_full": _r4(_g - _f)})

    # ── SO GHÉP CẶP THEO SEED ────────────────────────────────────────────
    # Cùng quy ước với cell 4g2: hiệu số theo từng seed (cùng val split, cùng
    # khởi tạo), KTC t(4), và kiểm định dấu chính xác với SÀN 0,0625 — 5 seed
    # cùng hướng là bằng chứng mạnh nhất mà thiết kế này cho phép.
    def _sign_test(diffs):
        d = [x for x in diffs if x == x and x != 0.0]
        n = len(d)
        if n == 0:
            return float("nan"), 0
        k = min(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
        p = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n) * 2.0
        return min(p, 1.0), n

    _T4 = 2.776   # t_{0.975, 4}
    print()
    print("  GNN − GBM, GHÉP CẶP THEO SEED   (bal-acc TB toàn bảng thuốc)")
    _rows_p = []
    for _v in GBM_VARIANTS:
        _diffs = [r["mean_bal"] - g["mean_bal"]
                  for r, g in zip(runs, gbm_runs[_v])
                  if r["mean_bal"] == r["mean_bal"]]
        _m, _sd = _ms(_diffs)
        _se = _sd / math.sqrt(len(_diffs)) if len(_diffs) > 1 else float("nan")
        _lo, _hi = _m - _T4 * _se, _m + _T4 * _se
        _p, _nsig = _sign_test(_diffs)
        _pos = sum(1 for x in _diffs if x > 0)
        _ci_ok, _sg_ok = (_lo > 0 or _hi < 0), _p <= 0.0625
        if _ci_ok and _sg_ok:
            _verdict = "PHÂN GIẢI ĐƯỢC"
        elif not _ci_ok and not _sg_ok:
            _verdict = "KHÔNG phân giải được (KTC chứa 0, dấu không đủ)"
        elif not _ci_ok:
            _verdict = "KHÔNG phân giải được (KTC chứa 0)"
        else:
            # Xảy ra khi len(SEEDS) < 5: sàn kiểm định dấu là 2/2^n > 0,0625,
            # nên không cấu hình nào đạt được dù hiệu ứng lớn đến đâu.
            _verdict = (f"KHÔNG phân giải được (sàn kiểm định dấu với "
                        f"{_nsig} seed là {2.0 / 2 ** _nsig:.4f})")
        print(f"    GNN − E_{_v:<6} {_m:>+7.4f}  KTC95 [{_lo:+.4f}, {_hi:+.4f}]"
              f"  dấu {_pos}/{len(_diffs)}  p={_p:.4f}   {_verdict}")
        print("      " + "  ".join(f"s{r['seed']}:{d:+.4f}"
                                   for r, d in zip(runs, _diffs)))
        _rows_p.append({"comparison": f"GNN_minus_GBM_{_v}",
                        "mean_diff": _r4(_m), "sd_diff": _r4(_sd),
                        "ci95_lo": _r4(_lo), "ci95_hi": _r4(_hi),
                        "n_seeds": len(_diffs), "n_positive": _pos,
                        "sign_test_p": _r4(_p), "resolvable": _verdict,
                        **{f"seed{r['seed']}_diff": _r4(d)
                           for r, d in zip(runs, _diffs)}})

    _gf, _ = _ms([r["mean_bal"] for r in gbm_runs.get("full", [])])
    _gn, _ = _ms([r["mean_bal"] for r in gbm_runs.get("noamr", [])])
    _gg, _ = _ms([r["mean_bal"] for r in runs])
    print()
    print(f"  TB TOÀN BẢNG   GNN {_gg:.3f} · E_full {_gf:.3f} · "
          f"E_noamr {_gn:.3f}")
    print(f"  resistome đóng góp cho GBM: {_gf - _gn:+.3f}")
    print()
    print("  CÁCH ĐỌC.")
    print("  · KTC chứa 0 ⇒ KHÔNG kết luận được GNN hơn hay kém GBM trên")
    print("    cohort này. Đó là một phát biểu hợp lệ và nên viết thẳng vào")
    print("    bài: độ chính xác tương đương, đóng góp nằm ở phân rã cơ chế.")
    print("  · E_full − E_noamr LỚN ⇒ GBM thật sự đọc resistome, nên nó KHÔNG")
    print("    phải một sàn dòng phát sinh và không thay được kNN ở vai đó.")
    print("  · E_full − E_noamr NHỎ ⇒ GBM cũng chỉ so khớp dòng; khi đó con số")
    print("    0,686 của kNN không phải là do kNN yếu.")

    emit_csv("t6c_baseline_gbm_perdrug", _rows_e)
    emit_csv("t6d_gnn_vs_gbm_paired", _rows_p)
    emit_csv("t6e_gbm_selected_hyperparams", _gchoice)

    del _GX, _GX_var, _gdrop
    gc.collect()


# ----------------------------------------------------------------------
# Cell 4g3 — BẤT ĐỊNH DO LẤY MẪU TẬP TEST, PHÉP KIỂM THEO TỪNG THUỐC,
#            VÀ TƯƠNG QUAN GIỮA HAI NHÁNH KẾT QUẢ   (MỚI)
#
# BA THỨ CELL NÀY SỬA.
#
# (1) Mọi "± sd" ở cell 4g là phương sai QUA SEED — tức nhiễu khởi tạo và
#     nhiễu val split. Nó KHÔNG phải bất định do lấy mẫu tập test. Với
#     n_test 112–331 mỗi thuốc, sai số chuẩn của balanced accuracy vào khoảng
#     0,017–0,028, tức khoảng tin cậy rộng ±0,03 đến ±0,06 — lớn hơn MỘT BẬC
#     so với biên độ 0,004 giữa bốn biểu diễn. Câu "độ chính xác phẳng" vì thế
#     phải đọc là KHÔNG PHÁT HIỆN ĐƯỢC KHÁC BIỆT, không phải không có khác
#     biệt. Cell này bootstrap trên chính các phân lập test để nói ra con số đó.
#
# (2) Chênh lệch so với đường cơ sở dòng chưa từng được kiểm định theo từng
#     thuốc, và 11 thuốc thì cần hiệu chỉnh so sánh đa chiều. Bootstrap ghép
#     cặp trên phân lập + hiệu chỉnh Benjamini–Hochberg.
#
# (3) Hai nhánh kết quả của bài — hợp lý cơ chế và chênh lệch trên dòng — chưa
#     bao giờ được nối với nhau. Nếu chúng KHÔNG tương quan thì không được
#     trình bày như thể chúng hỗ trợ nhau. Đây là phép đo quyết định điều đó.
print()
print("=" * 74)
print("BẤT ĐỊNH DO LẤY MẪU TẬP TEST  ·  BOOTSTRAP TRÊN PHÂN LẬP")

B_BOOT = _A.bootstrap
_rng_b = np.random.default_rng(31337)

# đường cơ sở dòng phát sinh sạch nhất đang có
_BASE_NAME, _BASE = (("kNN no-AMR-family", base_d["D2_no_amr_family"])
                     if "base_d" in globals() else ("kNN full", base_knn))
_BASE_PRED = knn_pred["D2"] if "knn_pred" in globals() else None
print(f"  đối chứng dùng: {_BASE_NAME}")
if _BASE_PRED is None:
    print("  ! chưa chạy cell 4f3 — sẽ dùng đường cơ sở C (còn chứa resistome)")

# dự đoán của mô hình theo từng seed, thu trong vòng lặp cell 4g
_MP = globals().get("seed_preds")
if not _MP:
    raise RuntimeError(
        "Không có seed_preds. Cell 4g bản mới phải lưu dự đoán test mỗi seed; "
        "chạy lại cell 4g trước khi chạy cell này.")
print(f"  {len(_MP)} seed · {B_BOOT} lần bootstrap")

def _bal(t, p):
    t = np.asarray(t); p = np.asarray(p)
    isR = t == 2
    if isR.sum() == 0 or (~isR).sum() == 0:
        return float("nan")
    return 0.5 * (float((p[isR] == 2).mean()) + float((p[~isR] != 2).mean()))

rows_stat = []
for d, name in enumerate(drugs):
    if _BASE_PRED is None or name not in _BASE_PRED:
        continue
    b_ix, b_true, b_pred = _BASE_PRED[name]
    # GHÉP THEO PHÂN LẬP. Đối chứng bỏ qua phân lập không có láng giềng nào
    # mang nhãn, mô hình thì không, nên hai bên không cùng tập mẫu. So trên
    # tập KHÁC NHAU rồi trừ là lỗi; ở đây lấy giao.
    _ipos = _MP[0]["idx_pos"]
    keep = [r for r, i in enumerate(b_ix) if int(i) in _ipos]
    if len(keep) < 20:
        continue
    kb = np.array(keep)
    t_c = b_true[kb]
    p_base = b_pred[kb]
    _mrow = [_ipos[int(b_ix[r])] for r in keep]
    p_model = np.stack([_MP[s]["pred"][_mrow, d] for s in range(len(_MP))])
    n = len(kb)
    obs_m = float(np.nanmean([_bal(t_c, p_model[s]) for s in range(len(_MP))]))
    obs_b = _bal(t_c, p_base)
    diffs, m_boot = [], []
    for _ in range(B_BOOT):
        bi = _rng_b.integers(0, n, n)
        bm = np.nanmean([_bal(t_c[bi], p_model[s][bi]) for s in range(len(_MP))])
        bb = _bal(t_c[bi], p_base[bi])
        if bm == bm and bb == bb:
            diffs.append(bm - bb); m_boot.append(bm)
    diffs = np.array(diffs); m_boot = np.array(m_boot)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # p hai phía cho H0: hiệu = 0, từ phân bố bootstrap của hiệu
    p_raw = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    p_raw = min(max(p_raw, 1.0 / len(diffs)), 1.0)
    rows_stat.append({
        "drug": name, "n_test_paired": n,
        "bal_model": _r4(obs_m),
        "bal_model_ci_lo": _r4(np.percentile(m_boot, 2.5)),
        "bal_model_ci_hi": _r4(np.percentile(m_boot, 97.5)),
        "bal_baseline": _r4(obs_b), "baseline": _BASE_NAME,
        "margin": _r4(obs_m - obs_b),
        "margin_ci_lo": _r4(lo), "margin_ci_hi": _r4(hi),
        "p_raw": _r4(p_raw),
        "plausibility": _r4(_ms([r["plaus"].get(name, float("nan"))
                                 for r in runs])[0]),
    })

# ── Benjamini–Hochberg qua 11 thuốc ──────────────────────────────────────
# Không hiệu chỉnh thì 11 phép kiểm độc lập ở mức 0,05 cho xác suất ít nhất
# một dương tính giả khoảng 43%. Bài có 11 thuốc nên đây là bắt buộc.
_o = sorted(range(len(rows_stat)), key=lambda i: rows_stat[i]["p_raw"])
_m = len(_o)
_prev = 1.0
for _rank, _i in enumerate(reversed(_o), start=1):
    _k = _m - _rank + 1
    _q = min(_prev, rows_stat[_i]["p_raw"] * _m / _k)
    rows_stat[_i]["q_BH"] = _r4(_q)
    _prev = _q
for r in rows_stat:
    r["significant_q05"] = int(r["q_BH"] < 0.05)

print()
print(f"  {'thuốc':<7}{'n':>5}{'mô hình':>10}{'KTC95':>17}{'đối chứng':>11}"
      f"{'chênh':>8}{'KTC95 chênh':>18}{'q(BH)':>8}")
for r in rows_stat:
    print(f"  {r['drug']:<7}{r['n_test_paired']:>5}{r['bal_model']:>10.3f}"
          f"  [{r['bal_model_ci_lo']:.3f},{r['bal_model_ci_hi']:.3f}]"
          f"{r['bal_baseline']:>11.3f}{r['margin']:>+8.3f}"
          f"  [{r['margin_ci_lo']:+.3f},{r['margin_ci_hi']:+.3f}]"
          f"{r['q_BH']:>8.4f}")
_nsig = sum(r["significant_q05"] for r in rows_stat)
print(f"  {_nsig}/{len(rows_stat)} thuốc có chênh lệch khác 0 ở q < 0,05 (BH)")
print()
print("  ĐÂY là khoảng tin cậy phải trích trong bài. Bề rộng của nó — chứ")
print("  không phải sd qua seed — là thước đo xem một chênh lệch có đọc được.")
_w = float(np.mean([r["bal_model_ci_hi"] - r["bal_model_ci_lo"] for r in rows_stat]))
print(f"  Bề rộng KTC trung bình của bal-acc: {_w:.3f}. Biên độ giữa bốn biểu")
print(f"  diễn ở cell 4g2 là 0,004, tức {_w / 0.004:.0f} lần nhỏ hơn: phép so")
print("  đó THIẾU LỰC, và phải viết là 'không phát hiện được khác biệt'.")
emit_csv("t15_perdrug_bootstrap", rows_stat, tagged=True)

# ── TƯƠNG QUAN GIỮA HAI NHÁNH KẾT QUẢ ────────────────────────────────────
print()
print("=" * 74)
print("HỢP LÝ CƠ CHẾ  ↔  CHÊNH LỆCH TRÊN ĐƯỜNG CƠ SỞ DÒNG")
print("  Nếu hai đại lượng này không tương quan thì chúng KHÔNG hỗ trợ nhau,")
print("  và bài báo không được trình bày chúng như thể có.")

def _spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])

_pl = np.array([r["plausibility"] for r in rows_stat], float)
_mg = np.array([r["margin"] for r in rows_stat], float)
_ac = np.array([r["bal_model"] for r in rows_stat], float)
_bs = np.array([r["bal_baseline"] for r in rows_stat], float)
_corr_rows = []
for lbl, v in (("margin_over_lineage", _mg), ("model_accuracy", _ac),
               ("lineage_baseline", _bs)):
    rho = _spearman(_pl, v)
    _rp = np.random.default_rng(7)
    _null = [abs(_spearman(_pl, _rp.permutation(v))) for _ in range(20000)]
    p = float(np.mean(np.array(_null) >= abs(rho) - 1e-12))
    _corr_rows.append({"x": "mech_plausibility", "y": lbl, "n_drugs": len(_pl),
                       "spearman_rho": _r4(rho), "p_permutation": _r4(p)})
    print(f"  plausibility vs {lbl:<22} rho {rho:+.3f}   p {p:.4f}")
emit_csv("t16_plaus_vs_margin", _corr_rows, tagged=True)
print()
print("  CÁCH ĐỌC. rho gần 0 với p lớn nghĩa là: thuốc mà mô hình lấy bằng")
print("  chứng đúng cơ chế nhất KHÔNG phải thuốc mà nó vượt phép so khớp dòng")
print("  nhiều nhất. Hai đại lượng TRỰC GIAO. Đó không phá bài — nó là lý do")
print("  phải báo cáo CẢ HAI: bằng chứng đúng chỗ không suy ra hiệu năng vượt")
print("  dòng, và hiệu năng vượt dòng không suy ra bằng chứng đúng chỗ.")

# ----------------------------------------------------------------------
# Cell 4i — GÓI TÁI LẬP: ACCESSION, SPLIT, CHÚ GIẢI, LUẬT KÊNH, CẤU HÌNH (MỚI)
#
# Mục "Availability of Code and Data" của bài cam kết phát hành: danh sách
# accession của toàn bộ phân lập, ba danh sách split, đầu ra AMRFinderPlus và
# bảng gán kênh đã chốt. Cell này ghi đúng những thứ đó ra CSV cạnh các bảng
# kết quả, nên lời cam kết trong bài kiểm chứng được chứ không phải lời hứa.
#
# Nó cũng ghi lại TOÀN BỘ cấu hình lần chạy. Không có file đó thì một bảng
# trong results/ không nói được nó sinh ra dưới MUTATION_MODE, POINT_POOLING,
# CHANNEL_MODE nào — và ba trục ấy chính là ba nhánh thử nghiệm của bài, nên
# lẫn chúng là lẫn kết luận.
print()
print("=" * 74)
print("GÓI TÁI LẬP")

_g = globals()

# ── 1. accession + split + nhãn quan sát được của từng phân lập ──────────
_st_arr = data["sample"].clade.cpu().numpy()
_tr = set(train_mask.cpu().numpy().nonzero()[0].tolist())
_va = set(val_mask.cpu().numpy().nonzero()[0].tolist())
_te = set(test_mask.cpu().numpy().nonzero()[0].tolist())
_yy = y.cpu().numpy()
_obs = _yy >= 0                      # ô thiếu nhãn được mã hoá y = -1

_iso = {}
_dfm = _g.get("df_merged")
if _dfm is not None and "isolate" in getattr(_dfm, "columns", []):
    _iso = dict(zip(_dfm["sample_accession"], _dfm["isolate"]))

rows_acc = []
for _i, _s in enumerate(samples):
    _split = ("train" if _i in _tr else "val" if _i in _va
              else "test" if _i in _te else "unassigned")
    _r = {"sample_accession": _s, "isolate": _iso.get(_s, ""),
          "ST_index": int(_st_arr[_i]), "split": _split,
          "n_labels_observed": int(_obs[_i].sum())}
    for _d, _dn in enumerate(drugs):
        _r[f"y_{_dn}"] = int(_yy[_i, _d]) if _obs[_i, _d] else ""
    rows_acc.append(_r)
emit_csv("r1_isolates_splits_labels", rows_acc, tagged=False)

_cnt = {}
for _r in rows_acc:
    _cnt[_r["split"]] = _cnt.get(_r["split"], 0) + 1
print(f"  {len(rows_acc)} phân lập: " +
      ", ".join(f"{k} {v}" for k, v in sorted(_cnt.items())))
if _cnt.get("unassigned"):
    print(f"  ! {_cnt['unassigned']} phân lập không nằm trong split nào.")
    print("    ĐÂY là chênh lệch bài phải nói ra, đừng làm tròn cho khớp tổng.")

# ── 2. chú giải như MÔ HÌNH thực sự dùng ─────────────────────────────────
# Không phải bản copy của TSV gốc. Đây là bản đã khớp Protein id vào nút CDS
# còn sống sau bộ lọc, tức thứ quyết định kết quả. Sai lệch giữa hai bản là
# lỗi hay gặp nhất khi người khác chạy lại.
_pg = _g.get("point_group", {})
_chan_of = _g.get("cds_channel", {})
_mode_of = _g.get("cds_evidence", {})
_dc_of = _g.get("cds_drugclass", {})
_amr_of = _g.get("amr_of_cds", {})
_degv = _g.get("_deg")

rows_ann = []
for _ix, _cid in enumerate(data.cds_ids):
    _sym = _pg.get(_cid) or _amr_of.get(_cid)
    if not _sym and str(_cid).endswith("::absent"):
        _sym = str(_cid)          # v2: nút ::absent trước đây không bao giờ vào r2
    if not _sym:
        continue
    _kind = ("point_mutation" if _cid in _pg else
             "absence" if str(_cid).endswith("::absent") else "allele")
    rows_ann.append({
        "cds_node_index": _ix,
        "cds_id": str(_cid),
        "symbol": str(_sym),
        "kind": _kind,
        "channel": str(_chan_of.get(_cid, "")),
        "evidence_mode": str(_mode_of.get(_cid, "")),
        "drug_classes": "|".join(sorted(str(x) for x in _dc_of.get(_cid, []))),
        "n_evidence_edges": int(_degv[_ix]) if _degv is not None else "",
    })
emit_csv("r2_annotation_as_used", rows_ann, tagged=True)
_bykind = {}
for _r in rows_ann:
    _bykind[_r["kind"]] = _bykind.get(_r["kind"], 0) + 1
print(f"  {len(rows_ann)} phần tử có chú giải trong đồ thị đã lọc: " +
      ", ".join(f"{k} {v}" for k, v in sorted(_bykind.items())))

# ── 3. bảng luật kênh đã chốt ───────────────────────────────────────────
_R_src = _g.get("_R")
if _R_src:
    rows_rule = []
    for _k, _t in enumerate(_R_src):
        _t = list(_t) + [""] * (4 - len(_t)) if len(_t) < 4 else list(_t)
        _p, _c, _e, _d = _t[0], _t[1], _t[2], _t[3]
        _d = _d if isinstance(_d, (set, frozenset, list, tuple)) else ([_d] if _d else [])
        rows_rule.append({"rule_index": _k, "pattern": str(_p),
                          "channel": str(_c), "evidence_mode": str(_e),
                          "drug_classes": "|".join(sorted(str(x) for x in _d))})
    emit_csv("r3_channel_rules", rows_rule, tagged=False)
    print(f"  {len(rows_rule)} luật gán kênh curate")
else:
    print("  ! không còn _R trong bộ nhớ — bỏ qua r3 (chạy lại cell kênh nếu cần)")

# ── 4. cấu hình lần chạy ────────────────────────────────────────────────
_ncar = int(sum(data[_r].edge_index.size(1) for _r in data.edge_types
                if _r[0] == "cds" and _r[2] == "sample"))
_cfg = {
    "run_tag": run_tag(),
    "MUTATION_MODE": MUTATION_MODE,
    "POINT_POOLING": POINT_POOLING,
    "CHANNEL_MODE": CHANNEL_MODE,
    "TOPK": TOPK,
    "GRAPH": _os.path.basename(str(_g.get("master_graph", ""))),
    "CORE_FAMILY_FILTER": _g.get("CORE_FAMILY_FILTER"),
    "CORE_RESCUE": _g.get("CORE_RESCUE"),
    "REQUIRE_FAMILY": _g.get("REQUIRE_FAMILY"),
    "ABSENT_CARRIERS": _g.get("ABSENT_CARRIERS"),
    "FAMILY_MODE": _g.get("FAMILY_MODE"),
    "SEEDS": ",".join(str(x) for x in SEEDS),
    "n_samples": len(samples),
    "n_drugs": len(drugs),
    "n_ST": int(_st_arr.max()) + 1,
    "n_cds_nodes": int(data["cds"].num_nodes),
    "n_mutation_nodes": (int(data["mutation"].num_nodes)
                         if "mutation" in data.node_types else 0),
    "n_carriage_edges": _ncar,
    "n_point_nodes": int(sum(1 for _c in data.cds_ids if _c in _pg)),
    "n_absent_nodes": int(sum(1 for _c in data.cds_ids
                              if str(_c).endswith("::absent"))),
    "n_channels_nonempty": int(sum(
        1 for _r in data.edge_types
        if _r[0] == "cds" and _r[2] == "sample"
        and data[_r].edge_index.numel() > 0)),
    "label_cells_observed": int(_obs.sum()),
    "label_cells_total": int(_obs.size),
    "label_coverage": _r4(float(_obs.sum()) / float(_obs.size)),
    "n_train": _cnt.get("train", 0), "n_val": _cnt.get("val", 0),
    "n_test": _cnt.get("test", 0), "n_unassigned": _cnt.get("unassigned", 0),
    "torch": torch.__version__,
    "cuda": str(torch.version.cuda or "cpu"),
    "deterministic_scatter": False,
}
emit_csv("r4_run_config", [_cfg], tagged=True)
print(f"  cấu hình {_cfg['run_tag']}: phủ nhãn "
      f"{100 * _cfg['label_coverage']:.1f}% "
      f"({_cfg['label_cells_observed']}/{_cfg['label_cells_total']} ô)")
print()
print("  TÊN GỌI. Trong bài, evidence mode của mất gen viết là 'loss' để không")
print("  trùng tên với KÊNH 'absence'; trong code nó vẫn là 'absence'. Cùng")
print("  một thứ, hai tên — r2 dùng tên của code.")
print()
print("  Bốn file r1–r4 là phần 'data availability' của bài. Thiếu chúng thì")
print("  người khác không tái lập được split, và mọi so sánh ghép cặp theo")
print("  phân lập trong bài trở thành không kiểm chứng được.")

# ----------------------------------------------------------------------
# Cell 4g2 — SO HAI CẤU HÌNH, GHÉP CẶP THEO SEED   (chạy sau khi đã có 2 file)
#
# Cách dùng: chạy cell 4g một lần với RUN_TAG = "A" và cấu hình A, một lần với
# RUN_TAG = "B" và cấu hình B, CÙNG danh sách SEEDS. Rồi chạy cell này.
#
# TẠI SAO GHÉP CẶP. Hai cấu hình dùng cùng seed thì có cùng val split và cùng
# khởi tạo. Phần lớn dao động giữa các lần chạy đến từ hai thứ đó, nên khi lấy
# hiệu số TRONG TỪNG SEED, phần dao động chung bị khử. So hai số trung bình
# rời rạc thì phải vượt ~2·sd (thường 0,02–0,03); so ghép cặp thì ngưỡng nhỏ
# hơn nhiều vì sd của HIỆU SỐ mới là cái đáng kể.
#
# GIỚI HẠN PHẢI NÓI TRƯỚC. Với k seed, phép kiểm hoán vị đổi dấu hai phía có
# p nhỏ nhất bằng 2/2^k. Với k = 5 thì p nhỏ nhất là 0,0625 — KHÔNG BAO GIỜ
# xuống dưới 0,05, dù hiệu số có rõ đến mấy. Nên đầu ra cần đọc của cell này
# là ĐỘ LỚN HIỆU SỐ và KHOẢNG TIN CẬY, không phải p. Muốn p có nghĩa thì cần
# 7 seed trở lên (2/128 = 0,016).
TAG_A, TAG_B = "all", "none"      # A - B

import json, os, itertools

def _load(t):
    p = f"seeds_{t}.json"
    _alt = os.path.join(globals().get("CSV_DIR", "."), p)
    if not os.path.exists(p) and os.path.exists(_alt):
        p = _alt
    if not os.path.exists(p):
        print(f"  ! thiếu {p} — chạy cell 4g với RUN_TAG = '{t}' trước.")
        return None
    with open(p) as f:
        return json.load(f)

A, B = _load(TAG_A), _load(TAG_B)
if A and B:
    # ── (1) hai file có thật sự chỉ khác MỘT thứ không? ──────────────────
    # Đây là bước dễ bỏ qua nhất và là bước hỏng nhiều kết luận nhất: so hai
    # lần chạy khác nhau ở hai chỗ rồi quy công cho một chỗ.
    ka, kb = A.get("config", {}), B.get("config", {})
    # v2: khoá chỉ có ở MỘT bên (file cũ chưa ghi GRAPH, ABSENT_CARRIERS...) KHÔNG
    # được coi là "giống nhau": giá trị thật của lần chạy cũ là không biết. In
    # riêng ra để người đọc tự đối chiếu với lịch sử lần chạy.
    _one = sorted(set(ka) ^ set(kb))
    diff = {k: (ka.get(k), kb.get(k)) for k in set(ka) & set(kb)
            if ka.get(k) != kb.get(k)}
    print(f"SO SÁNH  {TAG_A}  −  {TAG_B}")
    if _one:
        print("  ! khoá chỉ có ở một bên (không so được, phải tự đối chiếu):")
        for k in _one:
            print(f"      {k}: {ka.get(k, '—')}  vs  {kb.get(k, '—')}")
    if not diff and _one:
        print("  các khoá CHUNG trùng nhau — mọi khác biệt nằm ở các khoá một bên ở trên")
    elif not diff:
        print("  ! hai file có CÙNG cấu hình — không có gì để so.")
    elif len(diff) == 1:
        k, (va, vb) = next(iter(diff.items()))
        print(f"  khác nhau đúng một tham số:  {k} = {va}  vs  {vb}   ✓")
    else:
        print(f"  ! khác nhau {len(diff)} tham số — KHÔNG quy được kết quả cho")
        print("    riêng tham số nào:")
        for k, (va, vb) in sorted(diff.items()):
            print(f"      {k}: {va}  vs  {vb}")

    sa = {r["seed"]: r for r in A["runs"]}
    sb = {r["seed"]: r for r in B["runs"]}
    seeds = sorted(set(sa) & set(sb))
    only = sorted(set(sa) ^ set(sb))
    if only:
        print(f"  ! seed chỉ có ở một bên, bỏ qua: {only}")
    if len(seeds) < 2:
        print("  ! cần ít nhất 2 seed chung.")
    else:
        k = len(seeds)
        print(f"  {k} seed ghép cặp được: {seeds}")

        def _ttab(df):
            return {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
                    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145}.get(df, 1.96)

        def paired(field, fmt="{:+.4f}", label="", higher_better=True):
            a = np.array([sa[s][field] for s in seeds], float)
            b = np.array([sb[s][field] for s in seeds], float)
            d = a - b
            mu = d.mean()
            sd = d.std(ddof=1) if k > 1 else 0.0
            se = sd / np.sqrt(k) if k > 1 else 0.0
            hw = _ttab(k - 1) * se
            print()
            print(f"  {label}")
            print(f"    {TAG_A:>10}: " + "  ".join(f"{x:.4f}" for x in a)
                  + f"   TB {a.mean():.4f}")
            print(f"    {TAG_B:>10}: " + "  ".join(f"{x:.4f}" for x in b)
                  + f"   TB {b.mean():.4f}")
            print(f"    {'hiệu':>10}: " + "  ".join(fmt.format(x) for x in d))
            print(f"    hiệu TB {fmt.format(mu)} ± {sd:.4f}"
                  f"   ·  KTC 95% [{mu - hw:+.4f}, {mu + hw:+.4f}]")
            # kiểm hoán vị đổi dấu, chính xác khi k <= 20
            if k <= 20:
                allp = [abs(np.mean(d * np.array(sg)))
                        for sg in itertools.product([-1, 1], repeat=k)]
                p = float(np.mean(np.array(allp) >= abs(mu) - 1e-12))
                pmin = 2.0 / (2 ** k)
                print(f"    p (hoán vị đổi dấu, hai phía) = {p:.4f}"
                      f"   [p nhỏ nhất có thể với {k} seed: {pmin:.4f}]")
            nw, nt = int((d > 0).sum()), int((d == 0).sum())
            if nt == k:
                print(f"    {TAG_A} và {TAG_B} BẰNG NHAU ở cả {k} seed")
            else:
                print(f"    {TAG_A} thắng {nw}/{k} seed"
                      + (f" (hoà {nt})" if nt else ""))
            # higher_better=False cho các đại lượng mà CAO là XẤU — 'số nút hiệu
            # dụng' là một: nó đo độ TÁN của bằng chứng. Không có cờ này thì cell
            # in ra "nhánh allele tốt hơn" đúng vào lúc nó phân mảnh nặng nhất.
            _win_a = TAG_A if higher_better else TAG_B
            _win_b = TAG_B if higher_better else TAG_A
            if mu > 0 and (mu - hw) > 0:
                print(f"    -> KTC không chứa 0: {_win_a} tốt hơn, và độ lớn nằm"
                      f" trong [{mu - hw:+.4f}, {mu + hw:+.4f}].")
            elif mu < 0 and (mu + hw) < 0:
                print(f"    -> KTC không chứa 0: {_win_b} tốt hơn.")
            else:
                print(f"    -> KTC CHỨA 0: chưa phân biệt được. Với dữ liệu này,")
                print(f"       hiệu thật có thể lớn tới {abs(mu) + hw:.4f} theo")
                print(f"       chiều ngược lại — đừng chọn cấu hình dựa vào đây.")
            return mu, sd, hw

        def _has(f):
            return all(f in sa[s] and f in sb[s] for s in seeds)

        paired("mean_bal",   label="BAL-ACC TRUNG BÌNH (chỉ số chính)")
        paired("mean_roc",   label="AUC-ROC TRUNG BÌNH")
        paired("mean_pr",    label="AUC-PR TRUNG BÌNH")
        mu_p, _, hw_p = paired("mean_plaus", fmt="{:+.4f}",
                               label="HỢP LÝ CƠ CHẾ TRUNG BÌNH")

        # ── D1 ───────────────────────────────────────────────────────────
        # Thứ tự đọc: bal-acc TRƯỚC, D1 SAU. Nếu bal-acc đã lệch thì hai nhánh
        # không phải cùng một mô hình ở hai độ mịn nữa mà là hai mô hình khác
        # nhau, và chênh lệch quy kết không quy cho độ mịn được.
        if _has("lift_focus"):
            # ── HAI ĐIỀU KIỆN TIÊN QUYẾT ──────────────────────────────────
            _fa = {sa[s].get("focus") for s in seeds}
            _fb = {sb[s].get("focus") for s in seeds}
            _ea = np.array([sa[s].get("stop_epoch", -1) for s in seeds], float)
            _eb = np.array([sb[s].get("stop_epoch", -1) for s in seeds], float)
            _ok = True
            print()
            if _fa != _fb or len(_fa) != 1:
                print(f"  ! THUỐC TIÊU ĐIỂM KHÁC NHAU: {_fa} vs {_fb}")
                print("    Hai nhánh đang đo trên hai thuốc khác nhau — không so")
                print("    được. Nguyên nhân gần như chắc chắn là số nút curate")
                print("    đổi giữa hai lần chạy, tức MIN_PREV_POINT bị áp sai.")
                _ok = False
            _cap = (sum(1 for s in seeds if sa[s].get("hit_cap"))
                    + sum(1 for s in seeds if sb[s].get("hit_cap")))
            _und = (sum(1 for s in seeds if sa[s].get("undertrained"))
                    + sum(1 for s in seeds if sb[s].get("undertrained")))
            print(f"  công sức huấn luyện: {TAG_A} dừng TB epoch {_ea.mean():.0f}"
                  f" · {TAG_B} dừng TB epoch {_eb.mean():.0f}"
                  f" · chênh {_ea.mean() - _eb.mean():+.0f}")
            if _cap or _und:
                print(f"    ! {_cap} seed chạm trần epochs, {_und} seed thiếu "
                      "huấn luyện. Chênh lệch quy kết đo được có thể chỉ phản")
                print("      ánh một nhánh được luyện kỹ hơn. Tăng `epochs` và")
                print("      chạy lại CẢ HAI nhánh trước khi trích số này.")
            elif abs(_ea.mean() - _eb.mean()) > 0.35 * max(_ea.mean(), _eb.mean(), 1):
                print("    ! hai nhánh dừng ở epoch rất khác nhau (>35%). Kiểm")
                print("      tra xem có phải một nhánh khó hội tụ hơn không.")

            if _ok:
                _f = next(iter(_fa))
                paired("pmass_focus", fmt="{:+.4f}",
                       label=f"D1 · KHỐI LƯỢNG QUY KẾT TRÊN ĐỘT BIẾN CURATE [{_f}]")
                paired("lift_focus", fmt="{:+.4f}",
                       label=f"D1 · HIỆU SO VỚI NULL [{_f}]  <- CHỈ SỐ CHÍNH")
                paired("neff_focus", fmt="{:+.2f}", higher_better=False,
                       label=f"D1 · SỐ NÚT HIỆU DỤNG [{_f}] (CAO = bị tán ra)")
                paired("top1_focus", fmt="{:+.4f}",
                       label=f"D1 · PHẦN CỦA NÚT LỚN NHẤT [{_f}]  <- nhìn thấy được không")
                paired("rank_focus", fmt="{:+.1f}", higher_better=False,
                       label=f"D1 · HẠNG CỦA KÝ HIỆU TỐT NHẤT [{_f}] (THẤP = tốt)")
        elif ("lift_focus" in next(iter(sa.values()), {})
              or "lift_focus" in next(iter(sb.values()), {})):
            print()
            print("  ! một trong hai file chạy bằng cell 4g bản cũ, không có chỉ")
            print("    số D1. Chạy lại nhánh đó thì mới so được phần quy kết.")

        # ── (2) theo từng thuốc: thuốc nào NHẤT QUÁN dịch chuyển ─────────
        # Ghép cặp trong từng seed rồi lấy trung bình qua seed. Cột 'thắng'
        # là số seed mà A tốt hơn — thuốc thắng 5/5 với hiệu nhỏ đáng tin
        # hơn thuốc thắng 3/5 với hiệu lớn.
        print()
        print("  THEO TỪNG THUỐC — hiệu ghép cặp, trung bình qua seed")
        print(f"  {'thuốc':<8}{'bal ' + TAG_A[:5]:>11}{'bal ' + TAG_B[:5]:>11}"
              f"{'hiệu':>9}{'±sd':>8}{'thắng':>7}   {'hợp lý hiệu':>12}")
        rows = []
        for nm in A["drugs"]:
            da = np.array([sa[s]["bal"].get(nm, np.nan) for s in seeds], float)
            db = np.array([sb[s]["bal"].get(nm, np.nan) for s in seeds], float)
            if not np.isfinite(da).all() or not np.isfinite(db).all():
                continue
            dd = da - db
            pa = np.array([sa[s]["plaus"].get(nm, np.nan) for s in seeds], float)
            pb = np.array([sb[s]["plaus"].get(nm, np.nan) for s in seeds], float)
            rows.append((nm, da.mean(), db.mean(), dd.mean(),
                         dd.std(ddof=1) if k > 1 else 0.0,
                         int((dd > 0).sum()), int((dd == 0).sum()),
                         np.nanmean(pa - pb)))
        for nm, a_, b_, d_, s_, w_, t_, dp in sorted(rows, key=lambda r: -r[3]):
            mark = "  <-" if abs(d_) > 2 * s_ and s_ > 0 else ""
            # t_ = số seed hoà tuyệt đối. Không tách ra thì một thuốc hoà 3/3
            # hiện lên là 'thắng 0/3' và đọc thành thua.
            win = "    hoà" if t_ == k else f"{w_:>5}/{k}"
            print(f"  {nm:<8}{a_:>11.3f}{b_:>11.3f}{d_:>+9.3f}{s_:>8.3f}"
                  f"{win}   {dp:>+11.1%}{mark}")
        if rows:
            print(f"  ('<-' = |hiệu| > 2·sd của chính thuốc đó qua các seed:")
            print("   thuốc mà hiệu lớn hơn dao động seed của nó.)")
            nsw = sum(1 for r in rows if r[3] > 0)
            print(f"  {nsw}/{len(rows)} thuốc nghiêng về {TAG_A}.")
            print(f"  LƯU Ý: đếm theo thuốc KHÔNG phải phép kiểm — {len(rows)}"
                  f" thuốc này dùng chung một đồ thị và nhãn của chúng cộng")
            print("  tuyến mạnh (xem đường cơ sở B), nên chúng KHÔNG độc lập.")
            print("  Dùng phép so ghép cặp THEO SEED ở trên để kết luận; bảng")
            print("  này chỉ để xem hiệu số tập trung ở thuốc nào.")

        # ── D1 THEO TỪNG THUỐC ───────────────────────────────────────────
        # Thuốc nào chịu phân mảnh nặng nhất? Dự đoán trước khi nhìn: CIP, vì
        # parC_S80I và gyrA_S83L là hai ký hiệu trải trên nhiều allele nhất.
        # Ghi dự đoán ra đây để không tự khớp câu chuyện vào số liệu sau.
        if _has("lift_focus"):
            d1 = []
            for nm in A["drugs"]:
                pa = np.array([sa[s]["pmass"].get(nm, 0.0) for s in seeds], float)
                pb = np.array([sb[s]["pmass"].get(nm, 0.0) for s in seeds], float)
                if pa.max() <= 0 and pb.max() <= 0:
                    continue          # thuốc không có nút đột biến curate
                na = np.array([sa[s]["neff"].get(nm, 0.0) for s in seeds], float)
                nb = np.array([sb[s]["neff"].get(nm, 0.0) for s in seeds], float)
                ra = np.array([sa[s]["rank1"].get(nm, 0) for s in seeds], float)
                rb = np.array([sb[s]["rank1"].get(nm, 0) for s in seeds], float)
                dd = pa - pb
                d1.append((nm, pa.mean(), pb.mean(), dd.mean(),
                           dd.std(ddof=1) if k > 1 else 0.0,
                           int((dd > 0).sum()), int((dd == 0).sum()),
                           na.mean(), nb.mean(), ra.mean(), rb.mean()))
            if d1:
                print()
                print("  D1 THEO TỪNG THUỐC — khối lượng quy kết trên đột biến curate")
                print(f"  {'thuốc':<8}{TAG_A[:7]:>9}{TAG_B[:7]:>9}{'hiệu':>9}"
                      f"{'±sd':>8}{'thắng':>8}   {'nút hiệu dụng':>15}"
                      f"{'hạng':>12}")
                d1s = sorted(d1, key=lambda r: -r[3])
                for (nm, a_, b_, d_, s_, w_, t_, na_, nb_, ra_, rb_) in d1s:
                    win = "    hoà" if t_ == k else f"{w_:>5}/{k}"
                    print(f"  {nm:<8}{a_:>9.2%}{b_:>9.2%}{d_:>+9.2%}{s_:>8.2%}"
                          f"{win}   {na_:>6.1f} vs{nb_:>6.1f}"
                          f"{ra_:>6.0f} vs{rb_:>5.0f}")
                # ── BẢNG 10: D1 GHÉP CẶP, HAI NHÁNH ──────────────────
                emit_csv("t10_d1_compare", [
                    {"drug": nm, "arm_a": TAG_A, "arm_b": TAG_B, "n_seeds": k,
                     "attr_mass_a": _r4(a_), "attr_mass_b": _r4(b_),
                     "diff": _r4(d_), "diff_sd": _r4(s_),
                     "seeds_a_wins": w_, "seeds_tied": t_,
                     "neff_a": _r4(na_), "neff_b": _r4(nb_),
                     "rank_a": _r4(ra_), "rank_b": _r4(rb_)}
                    for (nm, a_, b_, d_, s_, w_, t_, na_, nb_, ra_, rb_) in d1s],
                    tagged=False)
                # bảng ghép cặp ở mức tổng — một dòng mỗi chỉ số
                _pair_rows = []
                for _f, _lab in (("mean_bal", "balanced_accuracy"),
                                 ("mean_roc", "auc_roc"),
                                 ("mean_pr", "auc_pr"),
                                 ("mean_plaus", "mech_plausibility"),
                                 ("pmass_focus", "D1_attr_mass_focus"),
                                 ("lift_focus", "D1_lift_vs_null_focus"),
                                 ("neff_focus", "D1_effective_nodes_focus"),
                                 ("top1_focus", "D1_top1_node_share_focus"),
                                 ("rank_focus", "D1_best_rank_focus")):
                    if not _has(_f):
                        continue
                    _a = np.array([sa[s_][_f] for s_ in seeds], float)
                    _b = np.array([sb[s_][_f] for s_ in seeds], float)
                    _d = _a - _b
                    _sd = _d.std(ddof=1) if k > 1 else 0.0
                    _hw = _ttab(k - 1) * (_sd / np.sqrt(k) if k > 1 else 0.0)
                    _ap = [abs(np.mean(_d * np.array(sg)))
                           for sg in itertools.product([-1, 1], repeat=k)]
                    _pair_rows.append({
                        "metric": _lab, "arm_a": TAG_A, "arm_b": TAG_B,
                        "n_seeds": k,
                        "mean_a": _r4(_a.mean()), "mean_b": _r4(_b.mean()),
                        "paired_diff": _r4(_d.mean()), "diff_sd": _r4(_sd),
                        "ci95_lo": _r4(_d.mean() - _hw),
                        "ci95_hi": _r4(_d.mean() + _hw),
                        "p_signflip": _r4(float(np.mean(
                            np.array(_ap) >= abs(_d.mean()) - 1e-12))),
                        "p_min_possible": _r4(2.0 / (2 ** k)),
                        "seeds_a_wins": int((_d > 0).sum()),
                        "seeds_tied": int((_d == 0).sum())})
                emit_csv("t11_paired", _pair_rows, tagged=False)

                print("  Cột 'nút hiệu dụng' là phép đo TRỰC TIẾP của phân mảnh và")
                print("  không phụ thuộc mô hình học được gì — nó chỉ đếm bằng chứng")
                print("  nằm trên bao nhiêu nút. Nếu cột này không đổi giữa hai")
                print("  nhánh thì công tắc POINT_POOLING chưa có tác dụng và mọi")
                print("  con số còn lại vô nghĩa: kiểm tra cell 4d2 trước.")

# ----------------------------------------------------------------------
# Cell 4h — ĐỌC KẾT QUẢ: bảng xếp hạng phần tử, ma trận thuốc × kênh, phân rã
#           một dự đoán. Tất cả đọc THẲNG ra khỏi mô hình, không cần explainer.
model.eval()
y = data["sample"].y            # lấy lại: data đã .to(device) ở cell trước
with torch.no_grad():
    o = model(data)
    tI, tR = (t.detach() for t in model.head.thresholds())

print("MA TRẬN THUỐC × KÊNH — đóng góp trung bình")
mat = o["contrib"].mean(0).cpu().numpy()          # [C, D]
_live = [c for c in range(len(CHANNELS)) if abs(mat[c]).max() > 1e-4]
print(f"  {'':<8}" + "".join(f"{CHANNELS[c][:11]:>13}" for c in _live))
for d, name in enumerate(drugs):
    print(f"  {name:<8}" + "".join(f"{mat[c, d]:>13.3f}" for c in _live))

# ── ĐỐI CHIẾU VI SINH TỰ ĐỘNG, thay vì đọc bằng mắt ────────────────────────
# Dùng DRUG_CLASS + lớp thuốc của từng phần tử (cell 4d) để tính, với mỗi thuốc,
# bao nhiêu phần trăm bằng chứng đến từ phần tử ĐÚNG LỚP THUỐC. Chỉ số này nói
# thẳng "học cơ chế hay học đồng-mang", không phải suy diễn bằng mắt.
print("\n  BẰNG CHỨNG CÓ ĐÚNG LỚP THUỐC KHÔNG?")
print(f"  {'thuốc':<8}{'hợp lý':>9}{'sai lớp':>10}{'nền':>8}   kênh lớn nhất")
# mech_breakdown() dựng ở cell 4g — cùng một công thức cho cả bảng này lẫn cột
# 'hợp lý' của bảng tổng hợp theo seed, nên hai chỗ không thể lệch nhau.
plaus, _wrong, _bgnd, _topch = mech_breakdown(o)
for name in drugs:
    print(f"  {name:<8}{plaus[name]:>9.1%}{_wrong[name]:>10.1%}"
          f"{_bgnd[name]:>8.1%}   {_topch[name]}")
mp = float(np.mean(list(plaus.values())))
print(f"  {'TRUNG BÌNH':<8}{mp:>9.1%}")
if mp < 0.5:
    print("\n    ✗ Phần lớn bằng chứng đến từ gene KHÔNG tác động lên lớp thuốc")
    print("      đó. Ví dụ đã thấy ở lần chạy trước: CIP được đoán bằng")
    print("      β-lactamase. Fluoroquinolone không bị β-lactamase phá — đó là")
    print("      đồng-mang theo dòng ESBL (ST131 vừa mang blaCTX-M vừa có gyrA")
    print("      S83L), không phải cơ chế. Mô hình đoán đúng trên quần thể này")
    print("      nhưng sai ngay ở chủng kháng CIP không mang ESBL.")

# ── KIỂM TRA SỤP HẠNG (mới) ────────────────────────────────────────────────
# Mắt thường rất dễ bỏ qua chuyện 12 dòng của bảng trên gần như tỉ lệ với nhau.
# Đo thẳng: chuẩn hoá mỗi dòng thành HỒ SƠ (tỉ lệ đóng góp giữa các kênh), rồi
# xem còn lại bao nhiêu chiều thật.
frac, lo = rank_collapse(mat)    # hàm dựng ở cell 4g
print(f"\n  KIỂM TRA SỤP HẠNG của hồ sơ kênh")
print(f"    phương sai theo thành phần: {np.round(frac[:4], 3)}")
print(f"    tương quan hồ sơ THẤP NHẤT giữa hai thuốc bất kỳ: {lo:.3f}")
# CẢ HAI điều kiện, không phải một. Chỉ nhìn thành phần 1 là sai: với ít
# thuốc, 3/4 thuốc thật sự giống nhau cũng đủ đẩy nó lên >0,9 mà không
# hề sụp hạng. Tương quan cặp THẤP NHẤT mới là chỉ dấu chắc chắn — nó
# chỉ cao khi MỌI cặp đều giống nhau.
if frac[0] > 0.9 and lo > 0.8:
    print("    ✗ SỤP VỀ HẠNG 1: 12 thuốc dùng chung MỘT hồ sơ cơ chế, chỉ khác")
    print("      hệ số nhân. Mô hình đã học 'điểm kháng thuốc chung' rồi chia")
    print("      tỉ lệ cho từng thuốc — đó là dấu hiệu của DÒNG, không phải cơ")
    print("      chế. Đối chiếu với đường cơ sở B: nếu hạng hiệu dụng của NHÃN")
    print("      cũng ≈1 thì đây là giới hạn dữ liệu; nếu ≥4 thì là lỗi mô hình.")
else:
    print("    ✓ các thuốc có hồ sơ cơ chế phân biệt được")

if "base_st" in dir():
    print("\n  SO VỚI ĐƯỜNG CƠ SỞ CHỈ-DÙNG-ST  (GNN = trung bình các seed)")
    print(f"    {'thuốc':<8}{'ST':>8}{'GNN':>8}{'chênh':>9}{'sd seed':>8}")
    for name in drugs:
        g = test_bal.get(name, float('nan'))
        b = base_st.get(name, float('nan'))
        sd = test_bal_sd.get(name, float('nan'))
        # Chênh nhỏ hơn dao động seed của chính thuốc đó thì không đọc được.
        mk = "  (< sd)" if abs(g - b) < sd else ""
        print(f"    {name:<8}{b:>8.3f}{g:>8.3f}{g-b:>+9.3f}{sd:>8.3f}{mk}")
    gd = np.nanmean([test_bal[d] - base_st[d] for d in drugs])
    print(f"    {'TB':<8}{'':>8}{'':>8}{gd:>+9.3f}")
    if gd < 0.03:
        print("\n    ✗ GNN gần như không thêm gì so với việc chỉ biết ST.")
        print("      Mọi bảng xếp hạng gene bên dưới phải đọc là 'đồng-mang theo")
        print("      dòng', KHÔNG được diễn giải nhân quả.")

# ── BẢNG 12-13: MA TRẬN THUỐC × KÊNH VÀ ĐỐI CHIẾU LỚP THUỐC ──────────────
emit_csv("t12_drug_channel", [
    dict([("drug", name)]
         + [(CHANNELS[c], _r4(mat[c, d])) for c in _live]
         + [("mech_plausibility", _r4(plaus[name])),
            ("wrong_class", _r4(_wrong[name])),
            # v2: trước đây khoá 'background' này GHI ĐÈ cột đóng góp của kênh
            # background ở trên (hai khoá trùng tên trong một dict). Đây là TỈ
            # PHẦN nền + unknown trong tổng bằng chứng — đại lượng khác hẳn.
            ("background_unknown_share", _r4(_bgnd[name])),
            ("top_channel", _topch[name])])
    for d, name in enumerate(drugs)], tagged=True)

# ── BẢNG 14: XẾP HẠNG PHẦN TỬ, MỌI THUỐC ─────────────────────────────────
# Bản trước lặp Python trên từng giá trị unique của mỗi kênh và chỉ chạy cho
# MỘT thuốc. Với 178k cds thì không mở rộng ra 11 thuốc được. Bản này gom bằng
# bincount: cùng con số, chạy một lần cho cả bảng.
_N = len(data.cds_ids)
_tot = np.zeros((_N, len(drugs)))
_cnt = np.zeros(_N)
for ch, (ei, ev, _) in o["detail"].items():
    if ei.numel() == 0:
        continue
    _e0 = ei[0].cpu().numpy()
    _V = ev.detach().cpu().numpy().astype(np.float64)
    for d in range(len(drugs)):
        _tot[:, d] += np.bincount(_e0, weights=_V[:, d], minlength=_N)
    _cnt += np.bincount(_e0, minlength=_N)
_mean = _tot / np.maximum(_cnt[:, None], 1)

def _label(cid):
    _id = str(cid)
    return (_id if _id.startswith("POINT::") or "::absent" in _id
            else f"{cds_amrname.get(cid, _id)}·{_id[:6]}")

TOP_N = 25
_elem_rows = []
for d, name in enumerate(drugs):
    _ord = np.argsort(-_tot[:, d])[:TOP_N]
    # hạng theo ĐỘ LỚN TRUNG BÌNH, để thấy phần tử nào chỉ mạnh vì hiếm
    _rm = {int(j): r + 1 for r, j in enumerate(np.argsort(-_mean[:, d])[:5000])}
    for r, j in enumerate(_ord):
        j = int(j)
        if _tot[j, d] <= 0:
            break
        _cid = data.cds_ids[j]
        _elem_rows.append({
            "drug": name, "rank_total": r + 1, "element": _label(_cid),
            "cds_id": str(_cid), "channel": cds_channel.get(_cid, "unknown"),
            "is_curated_point": int(str(_cid).startswith("POINT::")),
            "total_evidence": _r4(_tot[j, d]),
            "mean_evidence": _r4(_mean[j, d]),
            "n_samples": int(_cnt[j]),
            "rank_by_mean": _rm.get(j, ""),
        })
emit_csv("t14_elements", _elem_rows, tagged=True)

# In ra màn hình CHỈ thuốc tiêu điểm — bảng đầy đủ đã nằm trong CSV.
di = drugs.index(antibiotic)
print()
print(f"TOP PHẦN TỬ cho {antibiotic} — xếp theo TỔNG đóng góp (mean × n mẫu)")
print("  'hạng mean' = thứ hạng nếu chỉ xét độ lớn trung bình. Lệch nhiều nghĩa")
print("  là phần tử đó mạnh chủ yếu vì HIẾM — coi chừng ghi nhớ.")
print(f"  {'phần tử':<38}{'kênh':<20}{'tổng':>9}{'mean':>8}{'n mẫu':>7}{'hạng mean':>10}")
_shown = [r for r in _elem_rows if r["drug"] == antibiotic]
for r in _shown:
    warn = "  !" if r["n_samples"] < 10 else ""
    print(f"  {r['element'][:36]:<38}{r['channel']:<20}{r['total_evidence']:>9.1f}"
          f"{r['mean_evidence']:>8.2f}{r['n_samples']:>7}{str(r['rank_by_mean']):>10}{warn}")
_rare = [r for r in _shown if r["n_samples"] < 10]
if _rare:
    print(f"  ('!' = dưới 10 mẫu: {len(_rare)}/{len(_shown)} phần tử đầu bảng. Với")
    print("   960 mẫu huấn luyện, trọng số của chúng không định danh được.)")

# Phân rã một mẫu kháng, ở mức CƠ CHẾ
cand = (test_mask & (y[:, di] == 2)).nonzero(as_tuple=True)[0]
if cand.numel():
    i = int(cand[0])
    contrib = o["contrib"][i, :, di]
    print(f"\nPHÂN RÃ MỘT DỰ ĐOÁN — mẫu {samples[i]} · {antibiotic}")
    for c, v in zip(CHANNELS, contrib.tolist()):
        if abs(v) > 1e-3:
            print(f"    {c:<15}{v:>8.3f}")
    print(f"    {'-'*23}\n    {'z':<15}{float(o['z'][i, di]):>8.3f}"
          f"   (θ_I={float(tI[0, di]):.3f}  θ_R={float(tR[0, di]):.3f})")

# ══ DANH MỤC BẢNG ĐÃ GHI ═════════════════════════════════════════════════
print()
print(f"ĐÃ GHI {len(CSV_WRITTEN)} BẢNG CSV vào thư mục '{CSV_DIR}/':")
for _f in CSV_WRITTEN:
    print(f"  {_f}")
print()
print("  Chép cả thư mục này ra Drive nếu chạy trên Colab.")
print("  Bảng chịu lực của bài: t6_decomposition (sàn dòng vs mô hình),")
print("  t9_d1 + t10_d1_compare + t11_paired (D1), t4_containment (giới hạn).")
