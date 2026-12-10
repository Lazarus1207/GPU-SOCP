#!/usr/bin/env python3
"""Apply PhaseB switches (B1 REF / B2 WMODE=frob / B4 KAPPA) to preconditioner.c on the server.

Defaults preserve legacy behaviour exactly:
  PDHCG_BB_REF    = median (default) | max | geomean
  PDHCG_BB_WMODE  = l1 (default, legacy W_b) | frob (true Frobenius^2)
  PDHCG_BB_KAPPA  = 0/off (default) | kappa>1 caps |d_new/d_cur|

Usage: python3 apply_phaseb_patch_server.py /path/to/PDHCG/src/preconditioner.c
Idempotent-ish: aborts if anchors are missing (already patched or wrong tree).
"""
import sys, pathlib

def main():
    if len(sys.argv) < 2:
        print("usage: apply_phaseb_patch_server.py <preconditioner.c>"); return 2
    p = pathlib.Path(sys.argv[1]); s = p.read_text(encoding='utf-8', errors='replace'); orig = s
    if 'PDHCG_BB_WMODE' in s:
        print('already patched (PDHCG_BB_WMODE present), nothing to do'); return 0

    old = '''            const char *env_minb = getenv("PDHCG_BB_MIN_BLOCKS");
            const char *env_sign = getenv("PDHCG_BB_SIGN");'''
    new = '''            const char *env_minb = getenv("PDHCG_BB_MIN_BLOCKS");
            const char *env_sign = getenv("PDHCG_BB_SIGN");
            /* PhaseB B1/B2/B4 switches (defaults preserve legacy behaviour):
             *   PDHCG_BB_REF   = median (default) | max | geomean
             *   PDHCG_BB_WMODE = l1 (default, legacy W_b) | frob (true Frobenius^2)
             *   PDHCG_BB_KAPPA = 0/off (default) | >1 caps |d_new/d_cur| */
            const char *env_ref = getenv("PDHCG_BB_REF");
            const char *env_wmode = getenv("PDHCG_BB_WMODE");
            const char *env_kappa = getenv("PDHCG_BB_KAPPA");
            const double bb_kappa = env_kappa ? atof(env_kappa) : 0.0;'''
    assert old in s, 'anchor1 env parse not found'; s = s.replace(old, new, 1)

    old = '''                for (int b = 0; b < nb; ++b)
                {
                    int s = problem->cones.start_idx[b];
                    int len = cone_block_length(&problem->cones, b);
                    /* W_b^2 = sum_{j in B_b} (raw PC column scale)^2 */
                    double acc = 0.0;
                    for (int j = s; j < s + len && j < num_vars; ++j)
                        acc += pc_raw[j] * pc_raw[j];
                    w[b] = sqrt(acc);
                }'''
    new = '''                if (env_wmode && strcmp(env_wmode, "frob") == 0)
                {
                    /* B2: w[b] = ||A_Ruiz[:,B_b]||_F^2 (problem is still Ruiz-scaled
                     * here: PC scales are only applied at the end of this function),
                     * so eff[b] = w[b]/dcur^2 is the TRUE trace share. */
                    double *col_sq = (double *)safe_calloc((size_t)num_vars, sizeof(double));
                    for (int row = 0; row < num_cons; ++row)
                        for (int nz = problem->constraint_matrix->row_ptr[row];
                             nz < problem->constraint_matrix->row_ptr[row + 1]; ++nz)
                        {
                            int col = problem->constraint_matrix->col_ind[nz];
                            double v = problem->constraint_matrix->val[nz];
                            if (col >= 0 && col < num_vars) col_sq[col] += v * v;
                        }
                    for (int b = 0; b < nb; ++b)
                    {
                        int s = problem->cones.start_idx[b];
                        int len = cone_block_length(&problem->cones, b);
                        double acc = 0.0;
                        for (int j = s; j < s + len && j < num_vars; ++j) acc += col_sq[j];
                        w[b] = acc;
                    }
                    free(col_sq);
                }
                else
                {
                for (int b = 0; b < nb; ++b)
                {
                    int s = problem->cones.start_idx[b];
                    int len = cone_block_length(&problem->cones, b);
                    /* W_b^2 = sum_{j in B_b} (raw PC column scale)^2 */
                    double acc = 0.0;
                    for (int j = s; j < s + len && j < num_vars; ++j)
                        acc += pc_raw[j] * pc_raw[j];
                    w[b] = sqrt(acc);
                }
                }'''
    assert old in s, 'anchor2 W loop not found'; s = s.replace(old, new, 1)

    old = '''                /* the IMB used for the GATE: the max/median ratio, which
                 * is the one that is non-zero on this corpus. */
                double imb = imb_max;
                free(eff_sorted);'''
    new = '''                /* the IMB used for the GATE: the max/median ratio, which
                 * is the one that is non-zero on this corpus. */
                double imb = imb_max;
                /* B1: reference point for the rule target. median (default),
                 * max, or geometric mean of eff. All three differ only by a
                 * global factor; see PHASEB_IMPLEMENTATION.tex B1. */
                double ref_eff = med;
                const char *ref_name = "median";
                if (env_ref && strcmp(env_ref, "max") == 0) { ref_eff = emax; ref_name = "max"; }
                else if (env_ref && strcmp(env_ref, "geomean") == 0)
                {
                    double ls = 0.0; int ln = 0;
                    for (int b = 0; b < nb; ++b) if (eff[b] > 0.0) { ls += log(eff[b]); ++ln; }
                    if (ln > 0) ref_eff = exp(ls / (double)ln);
                    ref_name = "geomean";
                }
                free(eff_sorted);'''
    assert old in s, 'anchor3 imb not found'; s = s.replace(old, new, 1)

    assert 'double ratio = (med > 0.0) ? e / med : 1.0;' in s
    s = s.replace('double ratio = (med > 0.0) ? e / med : 1.0;',
                  'double ratio = (ref_eff > 0.0) ? e / ref_eff : 1.0;', 1)
    assert 'double ratio = (med > 0.0) ? eff[b] / med : 1.0;' in s
    s = s.replace('double ratio = (med > 0.0) ? eff[b] / med : 1.0;',
                  'double ratio = (ref_eff > 0.0) ? eff[b] / ref_eff : 1.0;', 1)

    old = '''                                double dnew = dcur[b] * pow(ratio, p2);
                                if (!(dnew > 0.0) || !isfinite(dnew))
                                    dnew = dcur[b];'''
    new = '''                                double dnew = dcur[b] * pow(ratio, p2);
                                if (!(dnew > 0.0) || !isfinite(dnew))
                                    dnew = dcur[b];
                                /* B4: step-size protection cap */
                                if (bb_kappa > 1.0 && dcur[b] > 0.0)
                                {
                                    if (dnew > dcur[b] * bb_kappa) dnew = dcur[b] * bb_kappa;
                                    else if (dnew < dcur[b] / bb_kappa) dnew = dcur[b] / bb_kappa;
                                }'''
    assert old in s, 'anchor4 dnew not found'; s = s.replace(old, new, 1)

    old = '''                                    "[bb] SPAN-GATE APPLIED: span(d_cur)=%.4f "
                                    "gamma %.3f -> %.3f (%d blocks)\\n",
                                    span, gamma, gamma_used, nb);'''
    new = '''                                    "[bb] SPAN-GATE APPLIED: span(d_cur)=%.4f "
                                    "gamma %.3f -> %.3f (%d blocks) ref=%s kappa=%.3f\\n",
                                    span, gamma, gamma_used, nb, ref_name, bb_kappa);'''
    assert old in s, 'anchor5 applied log not found'; s = s.replace(old, new, 1)

    assert s != orig
    p.write_text(s, encoding='utf-8')
    print('patched OK;', len(orig), '->', len(s))
    print('ref_eff', s.count('ref_eff'), '| bb_kappa', s.count('bb_kappa'), '| WMODE', s.count('PDHCG_BB_WMODE'))
    return 0

if __name__ == '__main__':
    sys.exit(main())
