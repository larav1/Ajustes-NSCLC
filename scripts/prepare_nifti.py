"""DICOM cru (TCIA NSCLC-Radiomics) -> NIfTI reamostrado a 1 mm.  Passos 1-6 do pipeline.

Para cada LUNG1-xxx:
  1. varre a pasta recursivamente e agrupa os .dcm por série (só cabeçalhos);
  2. escolhe o SEG e a série de CT que ele referencia (senão, a série de CT com mais cortes);
  3. lê o CT ordenado por posição z;
  4. lê o SEG mapeando CADA frame ao corte certo do CT (src/data/seg_loader.py);
  5. reamostra para 1x1x1 mm (CT linear, ar = -1000 HU; máscara linear + limiar 0,5);
  6. grava <out>/<paciente>/resampled/{ct,seg}_resampled.nii.gz e um manifesto CSV.

O manifesto lista TODOS os segmentos do SEG e quantos voxels cada um tem: é a prova
de que a máscara escolhida é o tumor primário e não uma mistura de segmentos.

Uso:  python scripts/prepare_nifti.py --raw data/raw/NSCLC-Radiomics/nsclc_radiomics --out data/interim
      (use --only LUNG1-001 LUNG1-007 para testar em poucos pacientes)
"""
import argparse, json, os, sys, traceback
from collections import defaultdict
import numpy as np, pandas as pd, pydicom, SimpleITK as sitk
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.seg_loader import load_seg_on_ct


def scan_series(patient_dir):
    """{SeriesInstanceUID: dict(modality, files[list])} lendo só cabeçalhos."""
    series = {}
    for root, _, files in os.walk(patient_dir):
        for f in files:
            path = os.path.join(root, f)
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True, force=False)
            except Exception:
                continue  # não é DICOM (ex.: LICENSE, .json)
            uid = str(getattr(ds, "SeriesInstanceUID", ""))
            if not uid:
                continue
            s = series.setdefault(uid, dict(modality=str(getattr(ds, "Modality", "?")), files=[], ds0=ds))
            s["files"].append(path)
    return series


def sort_ct_files(files):
    """Ordena os cortes pela posição ao longo da normal do plano (não pelo nome do arquivo)."""
    hdr = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    iop = np.array(hdr[0].ImageOrientationPatient, float)
    normal = np.cross(iop[:3], iop[3:])
    pos = [float(np.dot(normal, np.array(h.ImagePositionPatient, float))) for h in hdr]
    order = np.argsort(pos)
    return [files[i] for i in order]


def z_profile(files):
    """Regularidade do espaçamento entre cortes (cortes ausentes/duplicados distorcem o volume 3D)."""
    hdr = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    iop = np.array(hdr[0].ImageOrientationPatient, float); normal = np.cross(iop[:3], iop[3:])
    pos = np.sort([float(np.dot(normal, np.array(h.ImagePositionPatient, float))) for h in hdr])
    d = np.diff(pos); med = float(np.median(d)) if len(d) else 0.0
    return dict(ct_dz_mediana=round(med, 3), ct_dz_max_desvio=round(float(np.max(np.abs(d - med))), 3) if len(d) else 0.0,
                ct_n_irregulares=int((np.abs(d - med) > 0.05 * abs(med)).sum()) if len(d) else 0)


def read_ct(files):
    r = sitk.ImageSeriesReader(); r.SetFileNames(files)
    return sitk.Cast(r.Execute(), sitk.sitkFloat32)   # já aplica RescaleSlope/Intercept -> HU


def resample(img, spacing, is_mask):
    spacing = np.array(spacing, float)
    old_sp, old_sz = np.array(img.GetSpacing()), np.array(img.GetSize())
    new_sz = np.maximum(np.round(old_sz * old_sp / spacing).astype(int), 1)
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing(spacing.tolist()); f.SetSize([int(x) for x in new_sz])
    f.SetOutputOrigin(img.GetOrigin()); f.SetOutputDirection(img.GetDirection())
    f.SetTransform(sitk.Transform())
    f.SetInterpolator(sitk.sitkLinear)
    f.SetDefaultPixelValue(0.0 if is_mask else -1000.0)   # fora do FOV: ar, não "água"
    return f.Execute(sitk.Cast(img, sitk.sitkFloat32))


def process(pid, pdir, out_root, spacing):
    row = dict(PatientID=pid, status="ok")
    series = scan_series(pdir)
    segs = [u for u, s in series.items() if s["modality"] == "SEG"]
    cts = [u for u, s in series.items() if s["modality"] == "CT"]
    if not cts:
        raise RuntimeError("nenhuma série de CT encontrada")
    if not segs:
        raise RuntimeError("nenhum SEG encontrado")
    row["n_seg_series"] = len(segs); row["n_ct_series"] = len(cts)

    seg_uid = segs[0]
    seg_path = series[seg_uid]["files"][0]
    ref = None
    try:
        ref = str(pydicom.dcmread(seg_path, stop_before_pixels=True).ReferencedSeriesSequence[0].SeriesInstanceUID)
    except Exception:
        pass
    ct_uid = ref if ref in series and series[ref]["modality"] == "CT" else max(cts, key=lambda u: len(series[u]["files"]))
    row["ct_matches_seg_reference"] = bool(ref == ct_uid)

    ct_files = sort_ct_files(series[ct_uid]["files"])
    ct = read_ct(ct_files)
    row.update(z_profile(ct_files))
    row.update(n_slices=len(ct_files), ct_size=str(ct.GetSize()), ct_spacing=str(tuple(round(x, 3) for x in ct.GetSpacing())))

    seg, counts, picked, info = load_seg_on_ct(seg_path, ct_files, ct)
    row.update(info)
    row.update(seg_segments=json.dumps(counts, ensure_ascii=False), seg_picked=picked, seg_voxels_orig=int(counts[picked]))
    if counts[picked] == 0:
        raise RuntimeError(f"segmento '{picked}' vazio no CT original")

    ct_r = resample(ct, spacing, is_mask=False)
    seg_f = resample(seg, spacing, is_mask=True)
    seg_r = sitk.Cast(seg_f >= 0.5, sitk.sitkUInt8)
    if int(sitk.GetArrayViewFromImage(seg_r).sum()) == 0:      # tumor minúsculo: não perder
        seg_r = sitk.Cast(sitk.Resample(seg, ct_r, sitk.Transform(), sitk.sitkNearestNeighbor, 0), sitk.sitkUInt8)
    row["seg_voxels_resampled"] = int(sitk.GetArrayViewFromImage(seg_r).sum())
    row["seg_volume_ml"] = row["seg_voxels_resampled"] * float(np.prod(spacing)) / 1000.0

    d = os.path.join(out_root, pid, "resampled"); os.makedirs(d, exist_ok=True)
    sitk.WriteImage(sitk.Cast(ct_r, sitk.sitkInt16), os.path.join(d, "ct_resampled.nii.gz"), useCompression=True)
    sitk.WriteImage(seg_r, os.path.join(d, "seg_resampled.nii.gz"), useCompression=True)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", type=float, default=1.0); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    pats = sorted(p for p in os.listdir(a.raw) if os.path.isdir(os.path.join(a.raw, p)) and p.startswith("LUNG1-"))
    if a.only: pats = [p for p in pats if p in a.only]
    rows = []
    for p in tqdm(pats):
        try:
            rows.append(process(p, os.path.join(a.raw, p), a.out, (a.spacing,) * 3))
        except Exception as e:
            rows.append(dict(PatientID=p, status=f"ERRO: {type(e).__name__}: {e}"))
    df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True)
    mpath = os.path.join(a.out, "prepare_manifest.csv")
    if os.path.exists(mpath):   # mescla: pacientes reprocessados substituem a linha antiga; os demais são mantidos
        old = pd.read_csv(mpath)
        df = pd.concat([old[~old.PatientID.isin(df.PatientID)], df], ignore_index=True)
    df = df.sort_values("PatientID").reset_index(drop=True)
    df.to_csv(mpath, index=False)
    print(df.status.str.slice(0, 60).value_counts().to_string())
    bad = df[df.status != "ok"]
    if len(bad): print("\nPrimeiros erros:\n", bad[["PatientID", "status"]].head(5).to_string(index=False))
    if "seg_segments" in df: print("\nSEG com >1 segmento:", int((df.seg_segments.dropna().map(lambda s: len(json.loads(s))) > 1).sum()))