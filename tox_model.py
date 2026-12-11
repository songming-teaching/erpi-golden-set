import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool

# ---------- Graph Branch ----------
class GraphBranch(nn.Module):
    """Deeper GIN with per-layer normalisation and residual connections.

    Architecture spec §2.2 calls for capturing the exact molecular topology.
    Two GIN layers (the previous default) only propagate information up to a
    2-hop neighbourhood, which is insufficient for molecules with bridged
    rings or extended π systems. We use 4 layers with residuals so deeper
    stacking does not cause oversmoothing or vanishing gradients.
    """

    def __init__(self, in_feats=9, hidden=64, out_dim=256, num_layers=4):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        # First layer projects the raw atom-feature dim into `hidden`.
        mlp1 = nn.Sequential(nn.Linear(in_feats, hidden), nn.ReLU(),
                             nn.Linear(hidden, hidden))
        self.convs.append(GINConv(mlp1, train_eps=True))
        self.norms.append(nn.LayerNorm(hidden))
        # Subsequent layers operate in `hidden` dim and are skip-connected.
        for _ in range(num_layers - 1):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                nn.Linear(hidden, hidden))
            self.convs.append(GINConv(mlp, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden))
        self.lin = nn.Linear(hidden, out_dim)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        # First layer changes dim (in_feats -> hidden); cannot residual.
        x = F.relu(self.norms[0](self.convs[0](x, edge_index)))
        # Remaining layers are residual.
        for conv, norm in zip(self.convs[1:], self.norms[1:]):
            h = F.relu(norm(conv(x, edge_index)))
            x = x + h
        x = global_add_pool(x, batch)
        return self.lin(x)

# ---------- Fingerprint Branch ----------
class HighwayLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.nonlin = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())
    def forward(self, x):
        t = self.gate(x)
        h = self.nonlin(x)
        return t * h + (1 - t) * x

class FingerprintBranch(nn.Module):
    def __init__(self, in_dim=2048, hidden=256, out_dim=256, num_highway=2):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden)
        self.highways = nn.ModuleList([HighwayLayer(hidden) for _ in range(num_highway)])
        self.out = nn.Linear(hidden, out_dim)
    def forward(self, fp):
        x = F.relu(self.embed(fp))
        for hw in self.highways:
            x = hw(x)
        return self.out(x)

# ---------- Descriptor Branch ----------
class DescriptorBranch(nn.Module):
    def __init__(self, in_dim=184, hidden=128, out_dim=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )
    def forward(self, desc):
        return self.mlp(desc)

# ---------- Contrastive Projection ----------
class ContrastiveProjection(nn.Module):
    def __init__(self, in_dim=256, proj_dim=128):
        super().__init__()
        self.mlp_graph = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.ReLU(), nn.Linear(proj_dim, proj_dim))
        self.mlp_fp = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.ReLU(), nn.Linear(proj_dim, proj_dim))
    def forward(self, h_graph, h_fp):
        z_graph = self.mlp_graph(h_graph)
        z_fp = self.mlp_fp(h_fp)
        z_graph = F.normalize(z_graph, p=2, dim=-1, eps=1e-8)
        z_fp = F.normalize(z_fp, p=2, dim=-1, eps=1e-8)
        return z_graph, z_fp

# ---------- CGC Experts ----------
class ExpertMLP(nn.Module):
    def __init__(self, in_dim=256, hid_dim=128, out_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hid_dim, out_dim)
        )
    def forward(self, x): return self.mlp(x)

class CGCGate(nn.Module):
    def __init__(self, in_dim, num_experts):
        super().__init__()
        self.linear = nn.Linear(in_dim, num_experts)
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, fused): return self.softmax(self.linear(fused))

# ---------- Prediction Layer (CGC / PLE) ----------
class PredictionLayer(nn.Module):
    """CGC head with per-task Softmax gating over THREE symmetric experts.

    Architecture §2.3 specifies three experts — Fate, Tox, Shared — combined
    via a per-task Softmax gate. The previous implementation:
      - used asymmetric dims (Fate/Tox=256, Shared=64),
      - and ``cat([weighted_specific, shared_weight * shared_out])`` which is
        a concat, not a 3-way weighted sum.
    Both break the design intent: the per-task gate cannot actually trade
    off Shared vs Fate vs Tox when their dimensions differ, and the concat
    makes the shared expert a permanent appendage rather than a routed
    contributor. Here all three experts emit ``expert_out`` and the per-task
    Softmax gate produces a true convex combination.
    """

    def __init__(self, in_graph_dim=256, in_fp_dim=256, in_desc_dim=64,
                 fused_dim=256, expert_hidden=128, expert_out=256,
                 num_tasks=11):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(in_graph_dim + in_fp_dim + in_desc_dim, fused_dim),
            nn.LayerNorm(fused_dim), nn.ReLU())

        # Three symmetric experts — all emit `expert_out`-dim representations
        # so the per-task softmax gate operates on comparable signals.
        self.fate_expert = ExpertMLP(fused_dim, expert_hidden, expert_out)
        self.tox_expert = ExpertMLP(fused_dim, expert_hidden, expert_out)
        self.shared_expert = ExpertMLP(fused_dim, expert_hidden, expert_out)

        # Per-task Softmax gate over the 3 experts.
        self.gates = nn.ModuleList([CGCGate(fused_dim, 3) for _ in range(num_tasks)])

        # Task tower: receives the 3-way weighted sum directly.
        self.towers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(expert_out, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1, bias=True),
            ) for _ in range(num_tasks)
        ])

        # Task→theme grouping (drives gate-bias initialisation only; the gate
        # itself is fully learned). Index convention follows
        # prior_knowledge.ENDPOINT_KEYS.
        # Hazard endpoints (Fish, Daphnia, Algae, Bird, Bee, T_pyriformis):
        self.tox_tasks = [0, 1, 2, 3, 5, 6]
        # Fate endpoints (Degradable, Persistence, Bioaccumulation):
        self.fate_tasks = [7, 8, 9]
        # Exposure endpoints (Water_Soluble, Koc) → route to Shared by default:
        self.exposure_tasks = [4, 10]

        self.init_weights()

    def init_weights(self):
        # Gate-bias warm-start that nudges each task to start near the
        # theoretically appropriate expert. The Softmax in CGCGate normalises
        # these biases into an initial distribution; (2.0, 0.0, 0.0) yields
        # ~88% mass on the first expert at init, the gate is then free to
        # redistribute during training.
        # Gate input ordering: [fate, tox, shared]
        with torch.no_grad():
            for t in range(len(self.towers)):
                gate = self.gates[t]
                if t in self.fate_tasks:
                    gate.linear.bias.copy_(torch.tensor([2.0, 0.0, 0.0]))
                elif t in self.tox_tasks:
                    gate.linear.bias.copy_(torch.tensor([0.0, 2.0, 0.0]))
                elif t in self.exposure_tasks:
                    gate.linear.bias.copy_(torch.tensor([0.0, 0.0, 2.0]))
                else:
                    gate.linear.bias.copy_(torch.tensor([1.0, 1.0, 1.0]))

    def forward(self, h_graph, h_fp, h_desc):
        fused = torch.cat([h_graph, h_fp, h_desc], dim=-1)
        H_fused = self.fusion(fused)

        # (B, 3, expert_out) — stack the three experts to enable a single
        # weighted-sum reduction per task.
        experts = torch.stack([
            self.fate_expert(H_fused),
            self.tox_expert(H_fused),
            self.shared_expert(H_fused),
        ], dim=1)

        outputs = []
        for i in range(len(self.towers)):
            gate_weights = self.gates[i](H_fused)               # (B, 3) softmax
            combined = (experts * gate_weights.unsqueeze(-1)).sum(dim=1)  # (B, expert_out)
            outputs.append(self.towers[i](combined))
        return torch.cat(outputs, dim=-1)

# ---------- 整体模型 ----------
class MultiTaskToxModel(nn.Module):
    def __init__(self, num_tasks=11, graph_in=9, graph_hidden=128, graph_out=256,
                 fp_in=2048, fp_hidden=256, fp_out=256, desc_in=184, desc_hidden=128, desc_out=64,
                 proj_dim=128, fused_dim=256, expert_hidden=128, expert_out=256):
        super().__init__()
        self.graph_branch = GraphBranch(graph_in, graph_hidden, graph_out)
        self.fp_branch = FingerprintBranch(fp_in, fp_hidden, fp_out)
        self.desc_branch = DescriptorBranch(desc_in, desc_hidden, desc_out)
        self.contrast = ContrastiveProjection(graph_out, proj_dim)
        self.prediction = PredictionLayer(graph_out, fp_out, desc_out,
                                          fused_dim, expert_hidden, expert_out,
                                          num_tasks=num_tasks)

    def forward(self, data, fp, desc):
        h_graph = self.graph_branch(data)
        h_fp = self.fp_branch(fp)
        h_desc = self.desc_branch(desc)
        z_graph, z_fp = self.contrast(h_graph, h_fp)
        y_pred = self.prediction(h_graph, h_fp, h_desc)
        return y_pred, z_graph, z_fp, h_graph, h_fp, h_desc