import sys, os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from data_utils import smiles_to_graph, compute_descriptors
from tox_model import MultiTaskToxModel
from uncertainty_tools import UncertaintyEstimator

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class RiskPredictor:
    def __init__(self, model_path, pca_path, desc_stats_path, idf_vector,
                 alpha=0.5, beta=0.5, tau=0.7):
        """
        Parameters
        ----------
        tau : float
            Fallback scalar threshold used only when pca_path's checkpoint
            lacks a per-task threshold vector. The canonical path is the
            per-task quantile-calibrated threshold written by fit_pca.py.
        """
        # 加载模型
        self.model = MultiTaskToxModel(num_tasks=11).to(DEVICE)
        checkpoint = torch.load(model_path, map_location=DEVICE)
        # Trainer scripts save either a raw state_dict or a wrapped dict.
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        model_dict = self.model.state_dict()
        filtered_dict = {k: v for k, v in state_dict.items()
                         if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(filtered_dict)
        self.model.load_state_dict(model_dict, strict=False)
        self.model.eval()

        self.estimator = UncertaintyEstimator(pca_path, DEVICE)
        stats = torch.load(desc_stats_path, map_location='cpu')
        self.desc_mean = stats['mean'].to(DEVICE)
        self.desc_std = stats['std'].to(DEVICE)
        self.idf = idf_vector   # numpy array (2048,) float32
        self.alpha = alpha
        self.beta = beta
        # Use per-task τ when available, else fall back to scalar.
        self.tau_scalar = tau
        if self.estimator.per_task_threshold is not None:
            self.tau = self.estimator.per_task_threshold.detach().cpu().numpy()
        else:
            self.tau = None

    def _forward(self, graph_data, fp, desc):
        """返回 logits 和特征（用于不确定性估计）"""
        with torch.no_grad():
            logits, _, _, h_graph, h_fp, h_desc = self.model(graph_data, fp, desc)
        return logits, h_graph, h_fp, h_desc

    def predict(self, smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError("Invalid SMILES")

        # 图数据
        graph_data = smiles_to_graph(smi)
        if graph_data is None:
            raise ValueError("Invalid graph")
        graph_data = graph_data.to(DEVICE)

        # 指纹（应用TF‑IDF）
        fp_gen = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useFeatures=False)
        fp_array = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp_gen, fp_array)
        fp_array = fp_array * self.idf          # 应用TF‑IDF加权
        fp = torch.tensor(fp_array, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        # 描述符标准化
        raw_desc = compute_descriptors(mol)
        raw_desc = torch.tensor(raw_desc, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        desc = (raw_desc - self.desc_mean) / self.desc_std
        desc = torch.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)

        # 推理（无dropout）
        logits, h_graph, h_fp, h_desc = self._forward(graph_data, fp, desc)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()

        # 融合特征 -> 马氏距离
        fused = torch.cat([h_graph, h_fp, h_desc], dim=1).cpu().numpy()
        reduced = self.estimator.project_to_pca(fused)
        d_mah = self.estimator.mahalanobis_distance(reduced)[0]

        # MC Dropout方差（per-task, 不再聚合成标量）
        var_drop = self.estimator.mc_dropout_variance(
            self.model, graph_data, fp, desc
        )   # (num_tasks,) np.float32

        # Apply the same robust scaling fit_pca.py used so the per-task τ
        # we calibrated is on the same scale as what we compute here.
        mahal_scale = self.estimator.mahal_scale or 1.0
        var_scale = self.estimator.var_scale_per_task
        if var_scale is not None:
            var_scale_np = var_scale.detach().cpu().numpy()
        else:
            var_scale_np = np.ones_like(var_drop)
        var_norm = var_drop / np.maximum(var_scale_np, 1e-6)
        mahal_norm = float(d_mah) / max(mahal_scale, 1e-6)
        u_per_task = self.alpha * var_norm + self.beta * mahal_norm

        # Per-task trigger if the calibrated τ exists, else scalar fallback.
        if self.tau is not None:
            triggers = (u_per_task > self.tau)
            trigger_any = bool(triggers.any())
        else:
            triggers = (u_per_task > self.tau_scalar)
            trigger_any = bool((u_per_task.mean() > self.tau_scalar))

        return {
            'probs': probs.astype(float).tolist(),
            'var_dropout': var_drop.astype(float).tolist(),
            'mahal_dist': float(d_mah),
            'u_score': u_per_task.astype(float).tolist(),     # per-task vector
            'u_score_max': float(u_per_task.max()),
            'trigger_per_task': triggers.astype(bool).tolist(),
            'trigger_cognitive': trigger_any,
        }

if __name__ == '__main__':
    from data_utils import load_dataset as orig_load_dataset
    DATA_DIR = r"C:\Users\15315\Desktop\paper2ed\Data\organization"
    smiles, count_fp, desc, labels_df, tanimoto_mask = orig_load_dataset(DATA_DIR)
    # 计算IDF（与训练时一致）
    doc_freq = np.maximum(np.count_nonzero(count_fp, axis=0), 1)
    idf = np.log(len(count_fp) / doc_freq).astype(np.float32)

    predictor = RiskPredictor(
        model_path='checkpoints_full_pretrain_cgc_pcgrad/full_pretrain_cgc_pcgrad_best.pt',
        pca_path='pca_model.pth',
        desc_stats_path='desc_stats.pth',
        idf_vector=idf,
        alpha=0.5, beta=0.5, tau=0.7
    )

    test_smi = 'CC(=O)OC1=CC=CC=C1C(=O)O'
    result = predictor.predict(test_smi)
    for k, v in result.items():
        print(f"{k}: {v}")