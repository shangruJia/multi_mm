# -*- coding: utf-8 -*-
"""
Pathway Enrichment Analysis Module

Provides ORA and GSEA analysis for gene importance scores from survival model.
Supports Reactome and MSigDB Hallmark gene sets with MM-relevant pathway highlighting.

Usage:
    from pathway_analysis import run_pathway_analysis
    results = run_pathway_analysis(cfg, gene_importance_path, tag='full')
"""

import os
import re
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

try:
    import gseapy as gp
    HAS_GSEAPY = True
except ImportError:
    HAS_GSEAPY = False
    print("[WARNING] gseapy not installed. Install with: pip install gseapy>=1.1.3")


# =============================================================================
# MM-Relevant Pathway Keywords
# =============================================================================
MM_RELEVANT_KEYWORDS = {
    'upr_stress': [
        'unfolded protein', 'upr', 'er stress', 'endoplasmic reticulum',
        'ire1', 'xbp1', 'atf6', 'atf4', 'perk', 'eif2',
        'chaperone', 'heat shock', 'hsp', 'protein folding', 'misfolded',
        'proteasome', 'ubiquitin', 'erad', 'calnexin', 'calreticulin'
    ],
    'plasma_cell': [
        'plasma cell', 'b cell', 'immunoglobulin', 'antibody', 'secretion',
        'protein export', 'glycosylation', 'n-glycan', 'golgi', 'secretory'
    ],
    'cell_cycle_apoptosis': [
        'apoptosis', 'apoptotic', 'cell cycle', 'cell death', 'p53',
        'bcl', 'caspase', 'dna damage', 'dna repair', 'checkpoint',
        'mitotic', 'mitosis', 'g1/s', 'g2/m', 'myc', 'e2f'
    ],
    'signaling': [
        'nfkb', 'nf-kb', 'kappa b', 'jak', 'stat', 'mapk',
        'pi3k', 'akt', 'mtor', 'wnt', 'notch', 'hedgehog',
        'ras', 'raf', 'mek', 'erk', 'interferon'
    ],
    'bone_microenvironment': [
        'osteoclast', 'osteoblast', 'bone', 'rank', 'rankl',
        'cytokine', 'interleukin', 'il-6', 'il6', 'tnf', 'tgf',
        'inflammation', 'inflammatory', 'hypoxia', 'vegf'
    ]
}

CATEGORY_COLORS = {
    'upr_stress': '#E74C3C',
    'plasma_cell': '#3498DB',
    'cell_cycle_apoptosis': '#9B59B6',
    'signaling': '#2ECC71',
    'bone_microenvironment': '#F39C12',
    'other': '#95A5A6'
}


# =============================================================================
# Utility Functions
# =============================================================================
def classify_pathway(term):
    """Classify pathway into MM-relevant categories"""
    term_lower = str(term).lower().replace('_', ' ').replace('-', ' ')
    for category, keywords in MM_RELEVANT_KEYWORDS.items():
        for kw in keywords:
            if kw in term_lower:
                return category
    return 'other'


def wrap_label(text, width=40):
    return "\n".join(textwrap.wrap(str(text), width=width))


def parse_overlap(overlap_str):
    if not isinstance(overlap_str, str):
        return np.nan, np.nan
    m = re.match(r"(\d+)/(\d+)", overlap_str)
    if m:
        return int(m.group(1)), int(m.group(2))
    return np.nan, np.nan


# =============================================================================
# Data Loading
# =============================================================================
def load_gene_importance(filepath, gene_col='gene_name', score_col='mean_attr'):
    """
    Load gene importance scores from CSV
    
    Parameters
    ----------
    filepath : str
        Path to gene importance CSV
    gene_col : str
        Column name for gene symbols
    score_col : str
        Column name for importance scores
    
    Returns
    -------
    df : DataFrame
        Gene importance data
    rnk : Series
        Ranked gene scores for GSEA (gene -> score)
    """
    df = pd.read_csv(filepath)
    
    # Find columns flexibly
    gene_col_actual = None
    score_col_actual = None
    
    for col in df.columns:
        if gene_col.lower() in col.lower():
            gene_col_actual = col
        if score_col.lower() in col.lower():
            score_col_actual = col
    
    if gene_col_actual is None:
        raise ValueError(f"Cannot find gene column matching '{gene_col}'")
    if score_col_actual is None:
        raise ValueError(f"Cannot find score column matching '{score_col}'")
    
    # Clean data
    df_clean = df[[gene_col_actual, score_col_actual]].copy()
    df_clean.columns = ['gene', 'score']
    df_clean['gene'] = df_clean['gene'].astype(str).str.strip().str.upper()
    df_clean['score'] = pd.to_numeric(df_clean['score'], errors='coerce')
    df_clean = df_clean.dropna()
    
    # Remove duplicates (keep max absolute score)
    df_clean['abs_score'] = df_clean['score'].abs()
    df_clean = df_clean.sort_values('abs_score', ascending=False)
    df_clean = df_clean.drop_duplicates(subset=['gene'], keep='first')
    df_clean = df_clean.drop(columns=['abs_score'])
    
    # Create ranking series
    rnk = pd.Series(df_clean['score'].values, index=df_clean['gene'].values)
    rnk = rnk.sort_values(ascending=False)
    
    return df_clean, rnk


# =============================================================================
# ORA Analysis
# =============================================================================
def run_ora(gene_list, library):
    """Run ORA using Enrichr"""
    if not HAS_GSEAPY:
        return None
    
    try:
        enr = gp.enrichr(
            gene_list=gene_list,
            gene_sets=library,
            organism='Human',
            outdir=None,
            cutoff=1.0
        )
        res = enr.results
    except Exception as e:
        print(f"  ORA failed for {library}: {e}")
        return None
    
    if res is None or len(res) == 0:
        return None
    
    res = res.copy()
    res['Library'] = library
    
    # Parse overlap
    if 'Overlap' in res.columns:
        overlaps = res['Overlap'].apply(parse_overlap)
        res['OverlapK'] = [x[0] for x in overlaps]
        res['SetSize'] = [x[1] for x in overlaps]
        res['GeneRatio'] = res['OverlapK'] / res['SetSize']
    
    # Standardize FDR
    for col in ['Adjusted P-value', 'FDR', 'q-value']:
        if col in res.columns:
            res['FDR'] = pd.to_numeric(res[col], errors='coerce')
            break
    
    res['neglog10FDR'] = -np.log10(res['FDR'].replace(0, 1e-300))
    res['Category'] = res['Term'].apply(classify_pathway)
    
    return res


# =============================================================================
# GSEA Analysis
# =============================================================================
def run_gsea(rnk, library, out_dir, nperm=1000):
    """Run pre-ranked GSEA"""
    if not HAS_GSEAPY:
        return None, None
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Add small random noise to break ties (fixes duplicate values warning)
    rnk_noisy = rnk.copy()
    np.random.seed(42)
    noise = np.random.uniform(-1e-10, 1e-10, size=len(rnk_noisy))
    rnk_noisy = rnk_noisy + noise
    rnk_noisy = rnk_noisy.sort_values(ascending=False)
    
    try:
        pre = gp.prerank(
            rnk=rnk_noisy,
            gene_sets=library,
            processes=4,
            permutation_num=nperm,
            min_size=10,
            max_size=500,
            outdir=out_dir,
            seed=42,
            verbose=False
        )
        res = pre.res2d.copy()
    except Exception as e:
        print(f"  GSEA failed for {library}: {e}")
        return None, None
    
    if res is None or len(res) == 0:
        return None, None
    
    # Use Term column as index
    if 'Term' in res.columns:
        res.index = res['Term'].astype(str)
    
    res['Library'] = library
    res['Category'] = res.index.map(classify_pathway)
    
    # Standardize columns
    for col in ['FDR q-val', 'fdr', 'FDR']:
        if col in res.columns:
            res['fdr'] = pd.to_numeric(res[col], errors='coerce').fillna(1.0)
            break
    
    for col in ['NES', 'nes']:
        if col in res.columns:
            res['nes'] = pd.to_numeric(res[col], errors='coerce').fillna(0.0)
            break
    
    res['neglog10FDR'] = -np.log10(res['fdr'].replace(0, 1e-300))
    
    return pre, res


# =============================================================================
# Visualization
# =============================================================================
def plot_ora_dotplot(res, title, save_path, top_n=20, fdr_thresh=0.25):
    """Plot ORA results as dotplot"""
    if res is None or len(res) == 0:
        return
    
    df = res.copy()
    df_sig = df[df['FDR'] <= fdr_thresh]
    df = df_sig.head(top_n) if len(df_sig) >= 5 else df.head(top_n)
    
    if len(df) == 0:
        return
    
    df = df.sort_values('FDR', ascending=False)
    
    y_labels = [wrap_label(t, 45) for t in df['Term']]
    x = df['GeneRatio'].values if 'GeneRatio' in df.columns else np.ones(len(df))
    colors = df['neglog10FDR'].values
    sizes = df['OverlapK'].values if 'OverlapK' in df.columns else np.ones(len(df)) * 5
    
    fig, ax = plt.subplots(figsize=(10, max(5, 0.4 * len(df))))
    scatter = ax.scatter(x, range(len(df)), s=sizes**1.3*30, c=colors,
                         cmap='RdYlBu_r', alpha=0.85)
    
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(y_labels, fontsize=10)
    ax.set_xlabel('Gene Ratio', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, axis='x', linestyle='--', alpha=0.5)
    
    plt.colorbar(scatter, ax=ax, shrink=0.8, label='-log10(FDR)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_gsea_nes(res, title, save_path, top_n=25, fdr_thresh=0.25):
    """Plot GSEA NES barplot"""
    if res is None or len(res) == 0:
        return
    
    df = res.copy()
    df_sig = df[df['fdr'] <= fdr_thresh]
    
    if len(df_sig) >= 10:
        df_pos = df_sig[df_sig['nes'] > 0].nlargest(top_n//2, 'nes')
        df_neg = df_sig[df_sig['nes'] < 0].nsmallest(top_n//2, 'nes')
        df = pd.concat([df_pos, df_neg])
    else:
        df['abs_nes'] = df['nes'].abs()
        df = df.nlargest(top_n, 'abs_nes')
    
    if len(df) == 0:
        return
    
    df = df.sort_values('nes', ascending=True)
    
    y_labels = [wrap_label(t, 45) for t in df.index]
    nes = df['nes'].values
    
    # Colors: red for positive NES (risk), blue for negative (protective)
    bar_colors = ['#E74C3C' if n > 0 else '#3498DB' for n in nes]
    
    fig, ax = plt.subplots(figsize=(10, max(6, 0.4 * len(df))))
    ax.barh(range(len(df)), nes, color=bar_colors, alpha=0.85)
    
    ax.axvline(0, color='black', linewidth=1.5)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(y_labels, fontsize=10)
    ax.set_xlabel('Normalized Enrichment Score (NES)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, axis='x', linestyle='--', alpha=0.5)
    
    legend_elements = [
        mpatches.Patch(color='#E74C3C', label='Risk (NES > 0)'),
        mpatches.Patch(color='#3498DB', label='Protective (NES < 0)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {save_path}")


# =============================================================================
# Main Analysis Function
# =============================================================================
def run_pathway_analysis(
    cfg,
    gene_importance_path=None,
    tag='full',
    gene_col='gene_name',
    score_col='mean_attr',
    top_n_ora=50,
    nperm=1000,
    libraries=None,
    skip_ora=False,
    skip_gsea=False
):
    """
    Run complete pathway enrichment analysis
    
    Parameters
    ----------
    cfg : Config
        Configuration object with output directories
    gene_importance_path : str, optional
        Path to gene importance CSV (default: cfg.GENE_IMPORTANCE_DIR/gene_importance_agg_{tag}.csv)
    tag : str
        Analysis tag for file naming
    gene_col : str
        Column name for gene symbols
    score_col : str
        Column name for importance scores
    top_n_ora : int
        Number of top genes for ORA
    nperm : int
        Number of permutations for GSEA
    libraries : list, optional
        Gene set libraries to use (default: Reactome_2022, MSigDB_Hallmark_2020)
    skip_ora : bool
        Skip ORA analysis
    skip_gsea : bool
        Skip GSEA analysis
    
    Returns
    -------
    dict : Results dictionary with ORA and GSEA results
    """
    if not HAS_GSEAPY:
        print("ERROR: gseapy not installed. Install with: pip install gseapy>=1.1.3")
        return None
    
    if libraries is None:
        libraries = ['Reactome_2022', 'MSigDB_Hallmark_2020']
    
    # Setup directories
    pathway_dir = os.path.join(cfg.RESULTS_DIR, 'pathway_analysis')
    os.makedirs(pathway_dir, exist_ok=True)
    
    # Load gene importance
    if gene_importance_path is None:
        gene_importance_path = os.path.join(
            cfg.GENE_IMPORTANCE_DIR, f'gene_importance_agg_{tag}.csv'
        )
    
    if not os.path.exists(gene_importance_path):
        print(f"ERROR: Gene importance file not found: {gene_importance_path}")
        return None
    
    print("=" * 70)
    print("PATHWAY ENRICHMENT ANALYSIS")
    print("=" * 70)
    
    df, rnk = load_gene_importance(gene_importance_path, gene_col, score_col)
    print(f"\nLoaded {len(df)} genes")
    print(f"Score range: [{rnk.min():.6f}, {rnk.max():.6f}]")
    print(f"Positive (risk): {(rnk > 0).sum()}, Negative (protective): {(rnk < 0).sum()}")
    
    # Save ranking
    rnk_path = os.path.join(pathway_dir, f'gene_ranking_{tag}.csv')
    pd.DataFrame({'gene': rnk.index, 'score': rnk.values}).to_csv(rnk_path, index=False)
    
    results = {'ora': {}, 'gsea': {}}
    
    # ORA Analysis
    if not skip_ora:
        print("\n" + "=" * 70)
        print("ORA ANALYSIS")
        print("=" * 70)
        
        risk_genes = df[df['score'] > 0].nlargest(top_n_ora, 'score')['gene'].tolist()
        prot_genes = df[df['score'] < 0].nsmallest(top_n_ora, 'score')['gene'].tolist()
        
        for lib in libraries:
            print(f"\n[{lib}]")
            
            # Risk genes
            if len(risk_genes) >= 5:
                print(f"  Risk genes (n={len(risk_genes)})...")
                res = run_ora(risk_genes, lib)
                if res is not None:
                    results['ora'][f'risk_{lib}'] = res
                    save_path = os.path.join(pathway_dir, f'ORA_risk_{lib}_{tag}.png')
                    plot_ora_dotplot(res, f'ORA: Risk Genes - {lib}', save_path)
            
            # Protective genes
            if len(prot_genes) >= 5:
                print(f"  Protective genes (n={len(prot_genes)})...")
                res = run_ora(prot_genes, lib)
                if res is not None:
                    results['ora'][f'protective_{lib}'] = res
                    save_path = os.path.join(pathway_dir, f'ORA_protective_{lib}_{tag}.png')
                    plot_ora_dotplot(res, f'ORA: Protective Genes - {lib}', save_path)
    
    # GSEA Analysis
    if not skip_gsea:
        print("\n" + "=" * 70)
        print("PRE-RANKED GSEA")
        print("=" * 70)
        
        for lib in libraries:
            print(f"\n[{lib}]")
            gsea_dir = os.path.join(pathway_dir, 'GSEA', lib)
            pre, res = run_gsea(rnk, lib, gsea_dir, nperm=nperm)
            
            if res is not None:
                results['gsea'][lib] = res
                
                # Top pathways
                top_pos = res[res['nes'] > 0].nlargest(3, 'nes')
                top_neg = res[res['nes'] < 0].nsmallest(3, 'nes')
                
                print(f"  Top risk: {top_pos.index[0] if len(top_pos) > 0 else 'N/A'}")
                print(f"  Top protective: {top_neg.index[0] if len(top_neg) > 0 else 'N/A'}")
                
                save_path = os.path.join(pathway_dir, f'GSEA_{lib}_{tag}.png')
                plot_gsea_nes(res, f'Pre-ranked GSEA: {lib}', save_path)
    
    # Save results to Excel
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)
    
    xlsx_path = os.path.join(pathway_dir, f'pathway_results_{tag}.xlsx')
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        for key, res in results['ora'].items():
            res.to_excel(writer, sheet_name=f'ORA_{key}'[:31], index=False)
        for key, res in results['gsea'].items():
            # Handle case where Term is both index and column
            res_save = res.copy()
            if res_save.index.name == 'Term' or 'Term' in res_save.columns:
                res_save = res_save.reset_index(drop=True)
            else:
                res_save = res_save.reset_index()
            res_save.to_excel(writer, sheet_name=f'GSEA_{key}'[:31], index=False)
    print(f"  Saved: {xlsx_path}")
    
    # MM-relevant summary
    mm_terms = []
    for lib, res in results['gsea'].items():
        for term, row in res.iterrows():
            cat = classify_pathway(term)
            if cat != 'other':
                mm_terms.append({
                    'Term': term, 'NES': row['nes'], 'FDR': row['fdr'],
                    'Category': cat, 'Library': lib,
                    'Direction': 'Risk' if row['nes'] > 0 else 'Protective'
                })
    
    if mm_terms:
        mm_df = pd.DataFrame(mm_terms).sort_values('FDR')
        mm_path = os.path.join(pathway_dir, f'mm_relevant_pathways_{tag}.csv')
        mm_df.to_csv(mm_path, index=False)
        print(f"  Saved: {mm_path}")
        print(f"\n  Found {len(mm_df)} MM-relevant pathways")
    
    print("\n" + "=" * 70)
    print("PATHWAY ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"Results saved to: {pathway_dir}")
    
    return results
