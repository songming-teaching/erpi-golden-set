import numpy as np
import pandas as pd
import torch
import scipy.sparse                         # 新增：用于类型注解与稀疏矩阵加载
from torch.utils.data import Dataset
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch_geometric.data import Data
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

# -------- 原子特征编码 ----------
def atom_features(atom):
    feat = [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetNumRadicalElectrons(),
        int(atom.GetHybridization()),
        int(atom.GetChiralTag()),
        atom.GetTotalNumHs(),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
    ]
    return torch.tensor(feat, dtype=torch.float)

def smiles_to_graph(smi: str) -> Optional[Data]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    atom_feats = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.stack(atom_feats) if atom_feats else torch.zeros((0, 9))
    edge_index = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index.extend([[i, j], [j, i]])
    if edge_index:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index)

# -------- 数据集类 ----------
class DatasetStats:
    """Train-only statistics used to transform val/test inputs without leakage.

    Holds:
      - idf            : (D_fp,)  document-frequency log weights for TF-IDF
      - desc_mean      : (1, D_d) per-feature mean of rdkit descriptors
      - desc_std       : (1, D_d) per-feature std (zero-cols replaced by 1)
      - desc_median    : (D_d,)  per-feature median used for NaN imputation
    """
    __slots__ = ('idf', 'desc_mean', 'desc_std', 'desc_median')

    def __init__(self, idf, desc_mean, desc_std, desc_median):
        self.idf = idf
        self.desc_mean = desc_mean
        self.desc_std = desc_std
        self.desc_median = desc_median


class MultiTaskDataset(Dataset):
    """Multi-task dataset with train/val-aware statistics.

    Pass ``stats=None`` (the default) for the training split — IDF and the
    descriptor mean/std are fitted from this split's rows only.
    For val/test, pass the ``DatasetStats`` returned by ``train_ds.export_stats()``
    so the same transform is applied without leaking val statistics back into
    training inputs.
    """

    def __init__(
        self,
        smiles_list: List[str],
        labels_df: pd.DataFrame,
        count_fp: np.ndarray,
        rdkit_desc: np.ndarray,
        tanimoto_mask: Optional[scipy.sparse.csr_matrix] = None,
        mode: str = 'train',
        stats: Optional[DatasetStats] = None,
    ):
        self.smiles = smiles_list
        self.labels_df = labels_df.reset_index(drop=True)
        self.count_fp = count_fp
        self.rdkit_desc = rdkit_desc
        self.tanimoto_mask = tanimoto_mask
        self.mode = mode

        # 构建图
        self.graphs = []
        for smi in smiles_list:
            g = smiles_to_graph(smi)
            if g is None:
                g = Data(x=torch.zeros((1, 9)), edge_index=torch.empty((2, 0)))
            self.graphs.append(g)

        if stats is None:
            self._fit_tfidf()
            self._fit_normalize_descriptors()
        else:
            self._apply_tfidf(stats.idf)
            self._apply_normalize_descriptors(stats.desc_mean, stats.desc_std, stats.desc_median)

        self.endpoint_names = labels_df.columns.tolist()
        # Default global_indices == identity. Trainer scripts override this
        # with the actual train/val row ids when constructing per-split
        # datasets, so get_batch_neighbor_mask can map batch-local indices
        # back to the global Tanimoto matrix.
        self.global_indices = np.arange(len(self.smiles), dtype=np.int64)

    # ── TF-IDF ────────────────────────────────────────────────────────────
    def _fit_tfidf(self):
        """Compute IDF from this split's count_fp (train only)."""
        doc_freq = np.maximum(np.count_nonzero(self.count_fp, axis=0), 1)
        self.idf = np.log(len(self.count_fp) / doc_freq)
        self.tfidf_fp = self.count_fp * self.idf.reshape(1, -1)

    def _apply_tfidf(self, idf):
        """Transform with an externally supplied IDF (val/test path)."""
        self.idf = idf
        self.tfidf_fp = self.count_fp * idf.reshape(1, -1)

    # ── Descriptor Z-score ───────────────────────────────────────────────
    def _fit_normalize_descriptors(self):
        desc = self.rdkit_desc.astype(np.float32)
        median_vals = np.nanmedian(desc, axis=0)
        median_vals = np.where(np.isnan(median_vals), 0.0, median_vals)
        nan_mask = np.isnan(desc)
        desc[nan_mask] = np.take(median_vals, np.where(nan_mask)[1])
        self.desc_median = median_vals.astype(np.float32)
        self.desc_mean = desc.mean(axis=0, keepdims=True)
        self.desc_std = np.std(desc, axis=0, keepdims=True)
        self.desc_std[self.desc_std == 0] = 1.0
        self.normalized_desc = (desc - self.desc_mean) / self.desc_std
        self.normalized_desc = np.nan_to_num(self.normalized_desc, nan=0.0, posinf=0.0, neginf=0.0)

    def _apply_normalize_descriptors(self, desc_mean, desc_std, desc_median):
        desc = self.rdkit_desc.astype(np.float32)
        nan_mask = np.isnan(desc)
        if nan_mask.any():
            desc[nan_mask] = np.take(desc_median, np.where(nan_mask)[1])
        self.desc_mean = desc_mean
        self.desc_std = desc_std
        self.desc_median = desc_median
        self.normalized_desc = (desc - desc_mean) / desc_std
        self.normalized_desc = np.nan_to_num(self.normalized_desc, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Public API ───────────────────────────────────────────────────────
    def export_stats(self) -> DatasetStats:
        """Return the fitted statistics so val/test datasets can reuse them."""
        return DatasetStats(
            idf=self.idf.copy(),
            desc_mean=self.desc_mean.copy(),
            desc_std=self.desc_std.copy(),
            desc_median=self.desc_median.copy(),
        )

    def get_batch_neighbor_mask(self, batch_local_indices) -> torch.Tensor:
        """Return (B, B) bool tensor: True ⇒ that (i,j) pair has Tanimoto > 0.7
        and must be excluded from the InfoNCE negative set (semi-hard mining).

        Input ``batch_local_indices`` are dataset-local (0..len(self)-1); they
        are mapped through ``self.global_indices`` to look up the precomputed
        global Tanimoto matrix. Diagonal entries are set False here so the
        caller can mask them explicitly as "self" rather than confusing them
        with neighbours.
        """
        b = len(batch_local_indices)
        if self.tanimoto_mask is None:
            return torch.zeros(b, b, dtype=torch.bool)
        local = np.asarray(batch_local_indices, dtype=np.int64)
        gidx = self.global_indices[local]
        submat = self.tanimoto_mask[gidx][:, gidx]
        # tanimoto_mask is loaded as a sparsity-thresholded matrix already
        # (precomputed offline): any stored entry implies Tc > 0.7.
        dense = (submat.toarray() != 0)
        np.fill_diagonal(dense, False)
        return torch.from_numpy(dense)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        graph = self.graphs[idx]
        fp = torch.tensor(self.tfidf_fp[idx], dtype=torch.float)
        desc = torch.tensor(self.normalized_desc[idx], dtype=torch.float)
        label_vals = self.labels_df.iloc[idx].values.astype(np.float32)
        mask = ~np.isnan(label_vals)
        label_vals[~mask] = 0.0
        labels = torch.tensor(label_vals, dtype=torch.float)
        mask_t = torch.tensor(mask, dtype=torch.bool)
        return graph, fp, desc, labels, mask_t, idx

# -------- 辅助加载函数 ----------
def load_dataset(data_dir: str = r"C:\Users\15315\Desktop\paper2ed\Data\organization"):
    from pathlib import Path
    data_path = Path(data_dir)

    feat_path = data_path / "features.npz"
    feat_data = np.load(feat_path, allow_pickle=True)
    smiles_list = feat_data["smiles"].tolist()
    count_fp = feat_data["count_fp"]
    rdkit_desc = feat_data["rdkit_desc"]

    label_path = data_path / "master_table_riskscore.csv"
    labels_df = pd.read_csv(label_path)

    # 对齐 SMILES
    smile_to_idx = {smi: i for i, smi in enumerate(smiles_list)}
    label_smiles = labels_df['Canonical_SMILES'].tolist()
    valid_indices = [smile_to_idx[smi] for smi in label_smiles if smi in smile_to_idx]
    if valid_indices:
        labels_df = labels_df.iloc[[i for i, smi in enumerate(label_smiles) if smi in smile_to_idx]].reset_index(drop=True)
        aligned_idx = np.array(valid_indices)
        count_fp = count_fp[aligned_idx]
        rdkit_desc = rdkit_desc[aligned_idx]
        smiles_list = [smiles_list[i] for i in aligned_idx]
    else:
        raise RuntimeError("SMILES 对齐失败，请检查特征文件和标签文件的一致性。")

    label_cols = [c for c in labels_df.columns if c not in ('InChIKey', 'Canonical_SMILES')]
    labels_df = labels_df[label_cols]

    # Tanimoto 相似度矩阵 — 支持三种历史格式
    mask_path = data_path / "tanimoto_mask.npz"
    tanimoto_mask = None
    if mask_path.exists():
        loaded = False
        # 1) scipy.sparse.save_npz 标准格式
        try:
            tanimoto_mask = scipy.sparse.load_npz(mask_path)
            loaded = True
        except (ValueError, KeyError):
            pass
        # 2) np.savez_compressed 时把 sparse 对象直接 pickle 进 'tanimoto_sim'
        #    (Count-based Morgan&.py 写入的格式)
        if not loaded:
            try:
                data = np.load(mask_path, allow_pickle=True)
                if 'tanimoto_sim' in data.files:
                    raw = data['tanimoto_sim']
                    # 0-d object array containing the sparse matrix
                    if raw.dtype == object:
                        obj = raw.item() if raw.shape == () else raw[0]
                        tanimoto_mask = scipy.sparse.csr_matrix(obj)
                        loaded = True
                # 3) 手动展平的 CSR 组件（旧版 fallback）
                elif 'tanimoto_sim_data' in data.files:
                    tanimoto_mask = scipy.sparse.csr_matrix(
                        (data['tanimoto_sim_data'],
                         data['tanimoto_sim_indices'],
                         data['tanimoto_sim_indptr']),
                        shape=data['tanimoto_sim_shape']
                    )
                    loaded = True
            except Exception as e:
                print(f"警告：加载相似度掩码失败 ({e})，将不使用。")
        if not loaded:
            print(f"警告：tanimoto_mask.npz 格式未识别 (keys={list(np.load(mask_path, allow_pickle=True).files)})；不使用相似度掩码。")

    return smiles_list, count_fp, rdkit_desc, labels_df, tanimoto_mask

if __name__ == "__main__":
    smiles, count_fp, desc, labels, mask = load_dataset()
    print(f"Loaded {len(smiles)} molecules, {len(labels.columns)} endpoints")
    dataset = MultiTaskDataset(smiles, labels, count_fp, desc, tanimoto_mask=mask)
    g, fp, d, lab, msk, idx = dataset[0]
    print(f"Graph: x shape {g.x.shape}, edge_index shape {g.edge_index.shape}")
    print(f"TF-IDF FP: {fp.shape}, Desc: {d.shape}")
    print(f"Labels: {lab}, Mask: {msk}")
# ========== 添加在 data_utils.py 末尾 ==========
import numpy as np
from rdkit.Chem import Descriptors

# 训练时使用的 184 维描述符名称（严格按顺序）
DESC_NAMES_184 = [
    'MolWt', 'MolLogP', 'NumHDonors', 'NumHAcceptors',
    'NumRotatableBonds', 'TPSA', 'FractionCsp3', 'HeavyAtomCount',
    'NHOHCount', 'NOCount', 'NumAliphaticCarbocycles',
    'NumAliphaticHeterocycles', 'NumAliphaticRings',
    'NumAromaticCarbocycles', 'NumAromaticHeterocycles',
    'NumAromaticRings', 'NumSaturatedCarbocycles',
    'NumSaturatedHeterocycles', 'NumSaturatedRings',
    'RingCount', 'NumBridgeheadAtoms', 'NumSpiroAtoms',
    'BalabanJ', 'BertzCT', 'Chi0', 'Chi0n', 'Chi0v',
    'Chi1', 'Chi1n', 'Chi1v', 'Chi2n', 'Chi2v',
    'Chi3n', 'Chi3v', 'Chi4n', 'Chi4v',
    'HallKierAlpha', 'Ipc', 'Kappa1', 'Kappa2', 'Kappa3',
    'LabuteASA', 'PEOE_VSA1', 'PEOE_VSA2', 'PEOE_VSA3',
    'PEOE_VSA4', 'PEOE_VSA5', 'PEOE_VSA6', 'PEOE_VSA7',
    'PEOE_VSA8', 'PEOE_VSA9', 'PEOE_VSA10', 'PEOE_VSA11',
    'PEOE_VSA12', 'PEOE_VSA13', 'PEOE_VSA14',
    'SMR_VSA1', 'SMR_VSA2', 'SMR_VSA3', 'SMR_VSA4',
    'SMR_VSA5', 'SMR_VSA6', 'SMR_VSA7', 'SMR_VSA8',
    'SMR_VSA9', 'SMR_VSA10',
    'SlogP_VSA1', 'SlogP_VSA2', 'SlogP_VSA3', 'SlogP_VSA4',
    'SlogP_VSA5', 'SlogP_VSA6', 'SlogP_VSA7', 'SlogP_VSA8',
    'SlogP_VSA9', 'SlogP_VSA10', 'SlogP_VSA11', 'SlogP_VSA12',
    'EState_VSA1', 'EState_VSA2', 'EState_VSA3', 'EState_VSA4',
    'EState_VSA5', 'EState_VSA6', 'EState_VSA7', 'EState_VSA8',
    'EState_VSA9', 'EState_VSA10', 'EState_VSA11',
    'VSA_EState1', 'VSA_EState2', 'VSA_EState3', 'VSA_EState4',
    'VSA_EState5', 'VSA_EState6', 'VSA_EState7', 'VSA_EState8',
    'VSA_EState9', 'VSA_EState10',
    'fr_Al_COO', 'fr_Al_OH', 'fr_Al_OH_noTert', 'fr_ArN',
    'fr_Ar_COO', 'fr_Ar_N', 'fr_Ar_NH', 'fr_Ar_OH',
    'fr_COO', 'fr_COO2', 'fr_C_O', 'fr_C_O_noCOO',
    'fr_C_S', 'fr_HOCCN', 'fr_Imine', 'fr_NH0', 'fr_NH1',
    'fr_NH2', 'fr_N_O', 'fr_Ndealkylation1', 'fr_Ndealkylation2',
    'fr_Nhpyrrole', 'fr_SH', 'fr_aldehyde', 'fr_alkyl_carbamate',
    'fr_alkyl_halide', 'fr_allylic_oxid', 'fr_amide', 'fr_amidine',
    'fr_aniline', 'fr_aryl_methyl', 'fr_azide', 'fr_azo',
    'fr_barbitur', 'fr_benzene', 'fr_benzodiazepine', 'fr_bicyclic',
    'fr_diazo', 'fr_dihydropyridine', 'fr_epoxide', 'fr_ester',
    'fr_ether', 'fr_furan', 'fr_guanido', 'fr_halogen',
    'fr_hdrzine', 'fr_hdrzone', 'fr_imidazole', 'fr_imide',
    'fr_isocyan', 'fr_isothiocyan', 'fr_ketone', 'fr_ketone_Topliss',
    'fr_lactam', 'fr_lactone', 'fr_methoxy', 'fr_morpholine',
    'fr_nitrile', 'fr_nitro', 'fr_nitro_arom', 'fr_nitro_arom_nonortho',
    'fr_nitroso', 'fr_oxazole', 'fr_oxime', 'fr_para_hydroxylation',
    'fr_phenol', 'fr_phenol_noOrthoHbond', 'fr_phos_acid',
    'fr_phos_ester', 'fr_piperdine', 'fr_piperzine', 'fr_priamide',
    'fr_prisulfonamd', 'fr_pyridine', 'fr_quatN', 'fr_sulfide',
    'fr_sulfonamd', 'fr_sulfone', 'fr_term_acetylene', 'fr_tetrazole',
    'fr_thiazole', 'fr_thiocyan', 'fr_thiophene', 'fr_unbrch_alkane',
    'fr_urea'
]

# RDKit 描述符名称映射（解决大小写不一致问题）
_DESC_NAME_MAP = {
    'FractionCsp3': 'FractionCSP3',
    # 其他如有差异可在此补充，通常只需映射这一个
}

def compute_descriptors(mol):
    """
    计算与训练集完全一致的 184 维描述符向量（未经 Z‑score 标准化）。
    返回 numpy array, shape (184,), dtype=float32.
    """
    descs = []
    for name in DESC_NAMES_184:
        # 使用映射后的名称获取 RDKit 函数
        func_name = _DESC_NAME_MAP.get(name, name)
        try:
            descriptor_func = getattr(Descriptors, func_name)
        except AttributeError:
            # 如果映射后仍找不到，尝试原始名称
            descriptor_func = getattr(Descriptors, name)
        val = descriptor_func(mol)
        # 如果结果为 None 或无穷，替换为 0.0
        if val is None or not np.isfinite(val):
            val = 0.0
        descs.append(float(val))
    return np.array(descs, dtype=np.float32)