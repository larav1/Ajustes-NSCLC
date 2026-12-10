"""Executa o passo 9 corrigido para todos os pacientes.

Entrada : <ROOT>/<LUNG1-xxx>/resampled/{ct,seg}_resampled.nii.gz  (1 mm, HU bruto)
Saída   : <ROOT>/<LUNG1-xxx>/processed_v2/{ct_multi.npy, seg.npy} + roi_meta.csv

Uso: python scripts/run_step9.py --root /caminho/NSCLC-Radiomics [--oversize scale]
"""
import argparse, os, sys
import numpy as np, pandas as pd, nibabel as nib
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing.crop_roi import extract_roi, window_and_normalize, EmptyMaskError, ROILossError

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--shape", type=int, default=128)
ap.add_argument("--margin", type=int, default=10)
ap.add_argument("--oversize", default="scale", choices=["scale", "truncate", "error"])
ap.add_argument("--keep", default="largest", choices=["largest", "all"])
a = ap.parse_args()

rows = []
patients = sorted(p for p in os.listdir(a.root) if p.startswith("LUNG1-"))
for p in tqdm(patients):
    d = os.path.join(a.root, p)
    try:
        ct = nib.load(os.path.join(d, "resampled", "ct_resampled.nii.gz")).get_fdata(dtype=np.float32)
        seg = nib.load(os.path.join(d, "resampled", "seg_resampled.nii.gz")).get_fdata() > 0
        # recorta o HU ANTES de janelar (padding = ar real); depois gera os 2 canais
        ct_roi, seg_roi, meta = extract_roi(ct, seg, (a.shape,) * 3, a.margin, a.keep, 3, a.oversize, -1000.0)
        out = os.path.join(d, "processed_v2"); os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, "ct_multi.npy"), window_and_normalize(ct_roi))
        np.save(os.path.join(out, "seg.npy"), seg_roi)
        rows.append(dict(PatientID=p, status="ok", **meta))
    except (EmptyMaskError, ROILossError, FileNotFoundError) as e:
        rows.append(dict(PatientID=p, status=f"ERRO: {type(e).__name__}: {e}"))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.root, "roi_meta.csv"), index=False)
print(df.status.value_counts())
ok = df[df.status == "ok"]
print("escalados (tumor > FOV):", int((ok.scale < 1).sum()), "| múltiplos componentes:", int((ok.n_components > 1).sum()))
ok = ok.assign(frac_mantida=ok.mask_voxels_kept / ok.mask_voxels_total)
multi = ok[ok.n_components > 1]
print("\nPacientes com >1 componente (após fundir lacunas):", len(multi))
if len(multi):
    print("  fração da máscara mantida (só o maior componente): mediana", round(multi.frac_mantida.median(), 3), "| mínima", round(multi.frac_mantida.min(), 3))
    print(multi.sort_values("frac_mantida")[["PatientID", "n_components", "mask_voxels_total", "mask_voxels_kept", "frac_mantida"]].head(8).to_string(index=False))
assert (ok.mask_voxels_in_roi > 0).all(), "ROI vazia detectada"