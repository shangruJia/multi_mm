# -*- coding: utf-8 -*-
"""
Build a standardized cytogenetics table for R-ISS / R2-ISS.

Input: a raw CoMMpass seqFISH / CNV FlatFile (per-patient cytogenetic calls)
downloaded from the MMRF Researcher Gateway (or GDC-derived CNV/translocation
calls). Output: cytogenetics.csv with columns
    patient_id, del17p, t_4_14, t_14_16, gain_1q[, ldh_baseline]
where cytogenetic markers are binary 0/1 (NA allowed).

Column names differ across IA releases, so run --inspect first to print the raw
columns, then set the mapping via --map or edit DEFAULT_COLUMN_MAP below.

Usage:
    python -m scripts.build_cytogenetics --inspect --seqfish RAW.tsv
    python -m scripts.build_cytogenetics --seqfish RAW.tsv --out cytogenetics.csv \
        [--ldh LDH.csv] [--ldh-uln 280] [--cohort patient_ids.csv]
"""

import argparse
import sys
import pandas as pd


DEFAULT_COLUMN_MAP = {
    'del17p':  ['SeqWGS_Cp_17p13_20percent', 'SeqWGS_Cp_17p13', 'Del17p', 'del17p13',
                'DEL_17P', 'cyto_del17p'],
    't_4_14':  ['SeqWGS_WHSC1_CALL', 'SeqWGS_t_4_14', 't_4_14', 'T_4_14',
                'cyto_t_4_14', 'WHSC1'],
    't_14_16': ['SeqWGS_MAF_CALL', 'SeqWGS_t_14_16', 't_14_16', 'T_14_16',
                'cyto_t_14_16', 'MAF'],
    'gain_1q': ['SeqWGS_Cp_1q21_20percent', 'SeqWGS_Cp_1q21', 'Amp1q', 'gain1q',
                'GAIN_1Q', '1q21_gain', 'cyto_gain_1q'],
}

PID_CANDIDATES = ['patient_id', 'PUBLIC_ID', 'public_id', 'SAMPLE',
                  'Patient', 'sample_id', 'Study_Visit_ID']


def _find_pid_column(df):
    for c in PID_CANDIDATES:
        if c in df.columns:
            return c
    return df.columns[0]


def _resolve_mapping(df, override):
    resolved = {}
    for target, candidates in DEFAULT_COLUMN_MAP.items():
        if target in override:
            resolved[target] = override[target]
            continue
        for cand in candidates:
            if cand in df.columns:
                resolved[target] = cand
                break
    return resolved


def _to_binary(series):
    def conv(v):
        if pd.isna(v):
            return pd.NA
        s = str(v).strip().lower()
        if s in ('1', '1.0', 'true', 'yes', 'pos', 'positive', 'present', 'gain', 'amp'):
            return 1
        if s in ('0', '0.0', 'false', 'no', 'neg', 'negative', 'absent', 'none'):
            return 0
        try:
            return 1 if float(s) > 0 else 0
        except ValueError:
            return pd.NA
    return series.map(conv)


def _derive_pid(raw_pid):
    s = str(raw_pid)
    parts = s.split('_')
    if len(parts) >= 2 and parts[0].upper() == 'MMRF':
        return f"MMRF_{parts[1]}"
    return s


def build_from_gdc(cnv_path, sv_path=None, cohort_path=None,
                   del17p_thresh=2.0, gain1q_min=3.0):
    """Derive cytogenetics from GDC MMRF-COMMPASS files.

    cnv_path: a CSV of gene-level copy number, either
      - long format with columns [patient_id, gene_name, copy_number], or
      - wide matrix (index=patient_id, columns include TP53 and CKS1B).
      del(17p): TP53 copy_number < del17p_thresh -> 1
      gain(1q): CKS1B copy_number >= gain1q_min  -> 1
    sv_path: optional CSV of structural rearrangements / transcript fusions with
      a patient_id column and a free-text column naming the fusion partners
      (FGFR3/NSD2/WHSC1 -> t(4;14); MAF -> t(14;16)). If absent, translocation
      columns are left NA (use expression surrogates separately, and label them
      as such in the manuscript).
    Returns the standardized cytogenetics DataFrame.
    """
    cnv = pd.read_csv(cnv_path)
    if 'copy_number' in [c.lower() for c in cnv.columns] and \
       any(c.lower() in ('gene_name', 'gene', 'gene_symbol') for c in cnv.columns):
        cmap = {c.lower(): c for c in cnv.columns}
        pid_c = _find_pid_column(cnv)
        gene_c = cmap.get('gene_name', cmap.get('gene', cmap.get('gene_symbol')))
        cn_c = cmap.get('copy_number')
        cnv['_pid'] = cnv[pid_c].map(_derive_pid)
        cnv['_gene'] = cnv[gene_c].astype(str).str.upper()
        wide = cnv.pivot_table(index='_pid', columns='_gene', values=cn_c, aggfunc='min')
    else:
        pid_c = _find_pid_column(cnv)
        cnv = cnv.rename(columns={pid_c: '_pid'})
        cnv['_pid'] = cnv['_pid'].map(_derive_pid)
        cnv = cnv.set_index('_pid')
        cnv.columns = [str(c).upper() for c in cnv.columns]
        wide = cnv

    out = pd.DataFrame(index=wide.index)
    out['del17p'] = (wide['TP53'] < del17p_thresh).astype('Int64') if 'TP53' in wide.columns else pd.NA
    out['gain_1q'] = (wide['CKS1B'] >= gain1q_min).astype('Int64') if 'CKS1B' in wide.columns else pd.NA
    out['t_4_14'] = pd.NA
    out['t_14_16'] = pd.NA

    if sv_path:
        sv = pd.read_csv(sv_path)
        spid = _find_pid_column(sv)
        sv['_pid'] = sv[spid].map(_derive_pid)
        text_cols = [c for c in sv.columns if sv[c].dtype == object and c != spid]
        joined = sv.groupby('_pid')[text_cols].agg(
            lambda s: ' '.join(str(x) for x in s)).agg(' '.join, axis=1).str.upper()
        t414 = joined.str.contains('FGFR3|NSD2|WHSC1')
        t1416 = joined.str.contains(r'\bMAF\b')
        out['t_4_14'] = out.index.to_series().map(
            lambda p: 1 if t414.get(p, False) else 0)
        out['t_14_16'] = out.index.to_series().map(
            lambda p: 1 if t1416.get(p, False) else 0)

    out = out.reset_index().rename(columns={'index': 'patient_id', '_pid': 'patient_id'})
    if cohort_path:
        coh = pd.read_csv(cohort_path)
        keep = set(coh[_find_pid_column(coh)].map(_derive_pid).astype(str))
        out = out[out['patient_id'].astype(str).isin(keep)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqfish', default=None, help='Raw MMRF Gateway seqFISH/CNV FlatFile (tsv/csv)')
    ap.add_argument('--gdc-cnv', default=None,
                    help='GDC gene-level copy number (long [patient_id,gene_name,copy_number] or wide matrix)')
    ap.add_argument('--gdc-sv', default=None,
                    help='GDC structural rearrangement / transcript fusion CSV (optional, for translocations)')
    ap.add_argument('--del17p-thresh', type=float, default=2.0)
    ap.add_argument('--gain1q-min', type=float, default=3.0)
    ap.add_argument('--out', default='cytogenetics.csv')
    ap.add_argument('--ldh', default=None, help='Optional CSV with patient_id, ldh_baseline (raw U/L)')
    ap.add_argument('--cohort', default=None, help='Optional CSV with patient_id to restrict output')
    ap.add_argument('--inspect', action='store_true', help='Print raw columns and exit')
    ap.add_argument('--map', nargs='*', default=[],
                    help='Override mapping as target=rawcol (e.g. del17p=Del17p13)')
    args = ap.parse_args(argv)

    if args.gdc_cnv:
        out = build_from_gdc(args.gdc_cnv, sv_path=args.gdc_sv, cohort_path=args.cohort,
                             del17p_thresh=args.del17p_thresh, gain1q_min=args.gain1q_min)
        if args.ldh:
            ldh = pd.read_csv(args.ldh)
            lpid = _find_pid_column(ldh)
            ldh = ldh.rename(columns={lpid: 'patient_id'})
            ldh['patient_id'] = ldh['patient_id'].map(_derive_pid)
            col = 'ldh_baseline' if 'ldh_baseline' in ldh.columns else \
                [c for c in ldh.columns if 'ldh' in c.lower()][0]
            out = out.merge(ldh[['patient_id', col]].rename(columns={col: 'ldh_baseline'}),
                            on='patient_id', how='left')
        out.to_csv(args.out, index=False)
        print(f"Wrote {len(out)} patients -> {args.out} (GDC-derived)")
        for target in DEFAULT_COLUMN_MAP:
            if target in out.columns:
                n_pos = int((out[target] == 1).sum())
                n_na = int(out[target].isna().sum())
                print(f"  {target:8s}: positive={n_pos}, NA={n_na}")
        return 0

    if not args.seqfish:
        print("ERROR: provide --seqfish (MMRF Gateway) or --gdc-cnv (GDC).", file=sys.stderr)
        return 1

    sep = '\t' if args.seqfish.lower().endswith(('.tsv', '.txt')) else ','
    df = pd.read_csv(args.seqfish, sep=sep)

    if args.inspect:
        print(f"Rows: {len(df)} | Columns ({len(df.columns)}):")
        for c in df.columns:
            print('  ', c)
        return 0

    override = dict(kv.split('=', 1) for kv in args.map)
    mapping = _resolve_mapping(df, override)
    if not mapping:
        print("ERROR: no cytogenetic columns resolved. Run --inspect and pass --map.",
              file=sys.stderr)
        return 1
    print("Resolved column mapping:")
    for k, v in mapping.items():
        print(f"  {k:8s} <- {v}")
    missing = [m for m in DEFAULT_COLUMN_MAP if m not in mapping]
    if missing:
        print(f"  [WARN] unmapped markers (will be NA): {missing}")

    pid_col = _find_pid_column(df)
    out = pd.DataFrame()
    out['patient_id'] = df[pid_col].map(_derive_pid)
    for target, rawcol in mapping.items():
        out[target] = _to_binary(df[rawcol])
    for target in DEFAULT_COLUMN_MAP:
        if target not in out.columns:
            out[target] = pd.NA

    out = out.groupby('patient_id', as_index=False).max(numeric_only=False)

    if args.ldh:
        ldh = pd.read_csv(args.ldh)
        lpid = _find_pid_column(ldh)
        ldh = ldh.rename(columns={lpid: 'patient_id'})
        ldh['patient_id'] = ldh['patient_id'].map(_derive_pid)
        col = 'ldh_baseline' if 'ldh_baseline' in ldh.columns else \
            [c for c in ldh.columns if 'ldh' in c.lower()][0]
        ldh = ldh[['patient_id', col]].rename(columns={col: 'ldh_baseline'})
        out = out.merge(ldh, on='patient_id', how='left')

    if args.cohort:
        coh = pd.read_csv(args.cohort)
        cpid = _find_pid_column(coh)
        keep = set(coh[cpid].map(_derive_pid).astype(str))
        out = out[out['patient_id'].astype(str).isin(keep)]

    out.to_csv(args.out, index=False)
    print(f"\nWrote {len(out)} patients -> {args.out}")
    for target in DEFAULT_COLUMN_MAP:
        n_pos = int((out[target] == 1).sum())
        n_na = int(out[target].isna().sum())
        print(f"  {target:8s}: positive={n_pos}, NA={n_na}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
