import math
import numpy as np


# ZeroWeight Round-5 LPV MPC (Ratchet Simplified, 100% White-Box, Zero Neural Weights)
# Quintic-Hammerstein Velocity-Scheduled Step-Response Constrained Receding-Horizon MPC
K1_U = 0.10000
K2_U = 0.26000
K4_U = 0.20000
# FIR prediction of integrated plant residuals from 10 recent innovations
RES_GAIN = 0.28
RES_FIR = np.array([[0.141972, 0.143639, 0.0542, 0.011485, 0.064199, 0.130972, 0.15749, 0.135504, 0.133873, 0.176011, 0.219105, 0.214848, 0.157289, 0.109547], [-0.017695, -0.107662, -0.139293, -0.082468, -0.023497, -0.006588, -0.032175, -0.030938, 0.010735, 0.047028, 0.037012, -0.019592, -0.059583, -0.062109], [-0.088164, -0.119451, -0.063722, -0.005222, 0.013305, -0.011806, -0.010058, 0.031767, 0.068978, 0.060259, 0.003806, -0.036539, -0.039443, -0.017087], [-0.018539, 0.037224, 0.088039, 0.102803, 0.08223, 0.089773, 0.133948, 0.169367, 0.160747, 0.108806, 0.072566, 0.069879, 0.087127, 0.096694], [0.059059, 0.108473, 0.118046, 0.09512, 0.103495, 0.150084, 0.186177, 0.176599, 0.124046, 0.087075, 0.084478, 0.101598, 0.110347, 0.098308], [0.042572, 0.051551, 0.03027, 0.039176, 0.082236, 0.114969, 0.104845, 0.053258, 0.015493, 0.009522, 0.023844, 0.032121, 0.0229, 0.010899], [0.002342, -0.018528, -0.0048, 0.041273, 0.071633, 0.058409, 0.005211, -0.031737, -0.037335, -0.024894, -0.01815, -0.027041, -0.036371, -0.051986], [-0.023717, -0.007829, 0.043308, 0.077684, 0.06541, 0.011829, -0.026409, -0.030712, -0.01768, -0.009316, -0.018005, -0.026325, -0.040436, -0.039145], [0.019329, 0.070973, 0.104104, 0.091653, 0.039625, 0.002971, -0.001017, 0.01136, 0.020289, 0.012734, 0.005396, -0.008485, -0.008534, -0.020861], [0.052212, 0.082728, 0.064902, 0.008676, -0.030149, -0.033954, -0.021043, -0.013288, -0.022971, -0.034046, -0.050113, -0.052306, -0.066097, -0.088211]])
FIR_HI = 0.35
M_STEP = 24
H = 14

GU_MAT = np.array([[0.135088, 0.330121, 0.37832, 0.279786, 0.162774, 0.086568, 0.03698, 0.029535, 0.066433, 0.076798, 0.010964, -0.06106, -0.057608, -0.01281, 0.006488, 0.00748, 0.015005, 0.01238, -0.003968, -0.008554, 0.000618, 0.005229, 0.001721, -0.001132], [-0.001082, 0.100016, 0.123905, 0.070309, 0.009633, -0.018092, -0.018295, -0.000346, 0.020576, 0.020313, -0.006288, -0.029251, -0.024309, -0.008332, -0.001117, 0.000496, 0.003089, 0.002628, -0.000739, -0.000627, 0.002437, 0.003161, 0.001347, -8.4e-05], [0.034873, 0.06101, 0.066572, 0.050426, 0.031228, 0.019165, 0.012084, 0.011244, 0.017653, 0.020543, 0.010137, -0.003726, -0.005746, 0.001117, 0.004462, 0.003128, 0.00258, 0.001763, -0.000842, -0.001793, -0.00032, 0.000704, 0.000305, -0.000199]], dtype=np.float64)
GR_MAT = np.array([[0.181925, 0.186049, 0.181817, 0.162084, 0.129483, 0.093759, 0.06309, 0.040432, 0.025917, 0.017873, 0.012699, 0.006445, -0.001676, -0.009239, -0.012709, -0.010592, -0.005498, -0.001695, -0.000224, -0.000117, -0.000152, 3e-06, 6e-05, 5.5e-05], [0.042339, 0.033974, 0.022222, 0.00573, -0.011052, -0.021444, -0.023298, -0.019195, -0.01243, -0.005018, 0.001359, 0.004964, 0.005701, 0.004385, 0.001776, -0.000907, -0.001718, -0.000997, -0.000227, -0.000148, -0.000131, 9e-06, 5.9e-05, 3e-05], [0.030889, 0.032498, 0.032744, 0.030403, 0.025598, 0.019516, 0.013579, 0.008763, 0.005429, 0.003307, 0.001761, 0.000267, -0.001203, -0.002274, -0.002454, -0.001683, -0.000683, -0.000143, -1.6e-05, -2.4e-05, -3e-05, -1.2e-05, -1e-06, 5e-06]], dtype=np.float64)
W_INV = np.array([0.01343, 0.002168, 0.136044, 0.188993, 0.171171, 0.173788, -0.002388, 0.053294, -0.095604, -0.061332, -0.067187, -0.088216, -0.107843, -0.111185, -0.075768, 0.001869, -0.007295, -0.036505, -0.004396, -0.035642, -0.131059, -0.08868, -0.078154, -0.046493, -0.050271], dtype=np.float64)

W_JERK = 2.05000
W_JERK0_SCALE = 0.93000
GAMMA_WY = 0.87000
LAM_DU = 0.75000
LAM_D2U = 1.40000
KV_DU = 0.07000
KL_DU = 0.05000
KV_D2U = 0.03500
DU_MAX = 0.25000
BETA_Y = 0.89000
BETA_Y_HI_U = 0.60000
K_LEAK_RESTORE = 0.01000
HANDOVER_PRIOR_VAR = 0.014400
HANDOVER_R_VAR = 0.002000
V_PREVIEW_STEPS = 8
V_PREVIEW_BLEND = 0.45000

V_MIN, V_MAX, V_STEP = 2.0, 38.0, 0.5
N_VBINS = int(round((V_MAX - V_MIN) / V_STEP)) + 1


def _psi(u):
    au = abs(u)
    u2 = u * u
    return u * (1.0 + K1_U * au + (K2_U / 3.0) * u2 + (K4_U / 5.0) * u2 * u2)


def _dpsi(u):
    au = abs(u)
    u2 = u * u
    return 1.0 + 2.0 * K1_U * au + K2_U * u2 + K4_U * u2 * u2


def _psi_inv(ut):
    if abs(ut) < 1e-12:
        return 0.0
    sgn = 1.0 if ut >= 0.0 else -1.0
    target = abs(ut)
    x = min(2.0, target)
    for _ in range(5):
        x2 = x * x
        f = x * (1.0 + K1_U * x + (K2_U / 3.0) * x2 + (K4_U / 5.0) * x2 * x2) - target
        df = 1.0 + 2.0 * K1_U * x + K2_U * x2 + K4_U * x2 * x2
        x = max(0.0, x - f / df)
    return sgn * x


UT_MAX = _psi(2.0)


def _precompute_tables():
    idx_m = np.arange(M_STEP - 1, -1, -1, dtype=np.int64)[None, :] + np.arange(H, dtype=np.int64)[:, None]
    Dy = np.eye(H, dtype=np.float64)
    for i in range(1, H):
        Dy[i, i - 1] = -1.0

    wy = GAMMA_WY ** np.arange(H, dtype=np.float64)
    wj_vec = np.full(H, W_JERK, dtype=np.float64)
    wj_vec[0] *= W_JERK0_SCALE
    Wy_full = np.diag(wy) + (Dy.T * wj_vec[None, :]) @ Dy
    dy0_col = wj_vec[0] * Dy[0]

    D1TD1 = Dy.T @ Dy
    e0 = np.zeros(H, dtype=np.float64)
    e0[0] = 1.0

    rows = np.arange(H, dtype=np.int64)[:, None]
    cols = np.arange(H, dtype=np.int64)[None, :]
    diff_idx = np.maximum(0, rows - cols)
    lower_mask = rows >= cols

    gu_tab = np.empty((N_VBINS, M_STEP), dtype=np.float64)
    gr_tab = np.empty((N_VBINS, M_STEP), dtype=np.float64)
    ky_tab = np.empty((N_VBINS, H, H), dtype=np.float64)
    kd2_tab = np.empty((N_VBINS, H), dtype=np.float64)
    q_tab = np.empty((N_VBINS, H, H), dtype=np.float64)
    lmax_tab = np.empty(N_VBINS, dtype=np.float64)
    eye_h = np.eye(H, dtype=np.float64)

    for iv in range(N_VBINS):
        vg = V_MIN + iv * V_STEP
        p1 = (vg - 20.0) * 0.1
        pl = 1.0 / (1.0 + (vg * 0.125) ** 2)
        gu = GU_MAT[0] + p1 * GU_MAT[1] + pl * GU_MAT[2]
        gr = GR_MAT[0] + p1 * GR_MAT[1] + pl * GR_MAT[2]
        gu_tab[iv] = gu
        gr_tab[iv] = gr

        su_ext = np.cumsum(gu)[:H]
        S_mat = np.where(lower_mask, su_ext[diff_idx], 0.0)
        vh_pos = max(0.0, vg - 22.0)
        vl_pos = max(0.0, 14.0 - vg)
        lam1 = LAM_DU * (1.0 + KV_DU * vh_pos + KL_DU * vl_pos)
        lam2 = LAM_D2U * (1.0 + KV_D2U * vh_pos)

        Q = S_mat.T @ (Wy_full @ S_mat) + lam1 * eye_h + lam2 * D1TD1
        Q_inv = np.linalg.inv(Q)
        ky_tab[iv] = Q_inv @ S_mat.T
        kd2_tab[iv] = Q_inv @ (lam2 * e0)
        q_tab[iv] = Q
        lmax_tab[iv] = float(np.max(np.sum(np.abs(Q), axis=1)))

    return idx_m, wy, Wy_full, dy0_col, gu_tab, gr_tab, ky_tab, kd2_tab, q_tab, lmax_tab


(
    IDX_M, WY_VEC, WY_FULL, DY0_COL,
    GU_TAB, GR_TAB, KY_TAB, KD2_TAB, Q_TAB, LMAX_TAB
) = _precompute_tables()


def _project_dut(dut_vec, ut_prev, dut_max):
    out = dut_vec.copy()
    cur = ut_prev
    for h in range(H):
        d = max(-dut_max, min(dut_max, out[h]))
        nxt = max(-UT_MAX, min(UT_MAX, cur + d))
        out[h] = nxt - cur
        cur = nxt
    return out


class Controller:
    """
    ZeroWeight Round-5 LPV MPC:
    White-Box Quintic-Hammerstein LPV Step-Response Constrained Receding-Horizon MPC.
    """
    def __init__(self):
        self.call_idx = 0
        self.innov = [0.] * 10
        self.raw_next = None
        self.targ_hist = []
        self.r_hist = []
        self.v_hist = []
        self.dut_hist = [0.0] * (M_STEP - 1)
        self.drl_hist = [0.0] * (M_STEP - 1)
        self.prev_u = 0.0
        self.prev_ut = 0.0
        self.prev_dut = 0.0
        self.prev_roll = None
        self.y_anchor = 0.0
        self.last_y_pred = None
        self.s100_hat = 0.0
        self.P_s100 = HANDOVER_PRIOR_VAR

    def _reconstruct_warmup_u(self, t_now, r_now, v_now, fl, fr):
        if len(self.targ_hist) < 2:
            return max(-2.0, min(2.0, 0.45 * t_now - 0.50 * r_now))
        nf, nr = len(fl), len(fr)
        yt = np.empty(8, dtype=np.float64)
        rt = np.empty(8, dtype=np.float64)
        yt[0], yt[1], yt[2] = self.targ_hist[-2], self.targ_hist[-1], t_now
        rt[0], rt[1], rt[2] = self.r_hist[-2], self.r_hist[-1], r_now
        for i in range(5):
            yt[3 + i] = fl[i] if i < nf else (fl[-1] if nf > 0 else t_now)
            rt[3 + i] = fr[i] if i < nr else (fr[-1] if nr > 0 else r_now)
        p1 = (v_now - 20.0) * 0.1
        pl = 1.0 / (1.0 + (v_now * 0.125) ** 2)
        ym = 0.25 * (yt[2] + yt[3] + yt[4] + yt[5])
        feat = np.concatenate([yt, rt, p1 * yt[2:6], pl * yt[2:6], [ym * abs(ym)]])
        return float(np.clip(feat @ W_INV, -2.0, 2.0))

    def update(self, target_lataccel, current_lataccel, state, future_plan):
        k = self.call_idx
        self.call_idx += 1

        fl, fr, fv = future_plan.lataccel, future_plan.roll_lataccel, future_plan.v_ego
        y_now = float(current_lataccel)
        t_now = float(target_lataccel)
        r_now = float(state.roll_lataccel)
        v_now = float(state.v_ego)

        dr_now = 0.0 if self.prev_roll is None else (r_now - self.prev_roll)
        self.prev_roll = r_now

        if k < 80:
            u_dyn = self._reconstruct_warmup_u(t_now, r_now, v_now, fl, fr)
            ut_dyn = _psi(u_dyn)
            dut_dyn = 0.0 if k == 0 else (ut_dyn - self.prev_ut)
            self.dut_hist.append(dut_dyn)
            self.dut_hist.pop(0)
            self.drl_hist.append(dr_now)
            self.drl_hist.pop(0)
            self.targ_hist.append(t_now)
            self.r_hist.append(r_now)
            self.v_hist.append(v_now)
            self.prev_u, self.prev_ut, self.prev_dut = u_dyn, ut_dyn, dut_dyn
            self.y_anchor = y_now
            return float(u_dyn)

        self.v_hist.append(v_now)
        n_f = min(len(fl), len(fr), len(fv))
        take = min(H - 1, n_f)
        vm_now = float(np.mean(self.v_hist[-5:]))
        if take >= 3 and V_PREVIEW_STEPS > 0:
            vm_eff = (1.0 - V_PREVIEW_BLEND) * vm_now + V_PREVIEW_BLEND * float(np.mean(fv[:min(V_PREVIEW_STEPS, take)]))
        else:
            vm_eff = vm_now

        v_cl = max(V_MIN, min(V_MAX - 1e-6, vm_eff))
        f_idx = (v_cl - V_MIN) / V_STEP
        i0 = int(f_idx)
        w1 = f_idx - i0
        w0 = 1.0 - w1

        gu = w0 * GU_TAB[i0] + w1 * GU_TAB[i0 + 1]
        gr = w0 * GR_TAB[i0] + w1 * GR_TAB[i0 + 1]
        K_Y = w0 * KY_TAB[i0] + w1 * KY_TAB[i0 + 1]
        K_D2 = w0 * KD2_TAB[i0] + w1 * KD2_TAB[i0 + 1]

        abs_u_prev = abs(self.prev_u)
        if k == 80:
            self.y_anchor = y_now
        elif self.last_y_pred is not None:
            e_obs = y_now - self.last_y_pred
            if 81 <= k <= 88:
                g_sens = float(gu[k - 81])
                if g_sens > 1e-4:
                    K_s = (self.P_s100 * g_sens) / (g_sens * g_sens * self.P_s100 + HANDOVER_R_VAR)
                    ds = max(-0.15, min(0.15, K_s * e_obs))
                    new_s = max(-0.45, min(0.45, self.s100_hat + ds))
                    ds = new_s - self.s100_hat
                    self.s100_hat = new_s
                    self.P_s100 = (1.0 - K_s * g_sens) * self.P_s100
                    slot_idx = len(self.dut_hist) - (k - 80)
                    if 0 <= slot_idx < len(self.dut_hist):
                        self.dut_hist[slot_idx] += ds
                    e_obs -= g_sens * ds

            hi_blend = min(1.0, max(0.0, (abs_u_prev - 0.80) / 0.80))
            beta_eff = (1.0 - hi_blend) * BETA_Y + hi_blend * BETA_Y_HI_U
            self.y_anchor = self.last_y_pred + beta_eff * e_obs

        R = np.empty(H, dtype=np.float64)
        roll_fut = np.empty(H, dtype=np.float64)
        R[0], roll_fut[0] = t_now, r_now
        if take > 0:
            R[1:1 + take] = fl[:take]
            roll_fut[1:1 + take] = fr[:take]
        if 1 + take < H:
            R[1 + take:] = R[take]
            roll_fut[1 + take:] = roll_fut[take]

        droll_fut = np.empty(H, dtype=np.float64)
        droll_fut[0] = dr_now
        droll_fut[1:] = roll_fut[1:] - roll_fut[:-1]

        dut_vec = np.zeros(M_STEP - 1 + H, dtype=np.float64)
        dut_vec[:M_STEP - 1] = self.dut_hist
        drl_vec = np.empty(M_STEP - 1 + H, dtype=np.float64)
        drl_vec[:M_STEP - 1] = self.drl_hist
        drl_vec[M_STEP - 1:] = droll_fut

        y_eq = float(np.sum(gu)) * self.prev_ut + float(np.sum(gr)) * r_now
        dy_free = (dut_vec[IDX_M] @ gu) + (drl_vec[IDX_M] @ gr) - K_LEAK_RESTORE * (self.y_anchor - y_eq)
        y_free = self.y_anchor + np.cumsum(dy_free)

        if self.raw_next is not None:
            self.innov = [max(-.12,min(.12,y_now-self.raw_next))] + self.innov[:-1]
        self.raw_next = y_now + float(dy_free[0])
        y_free += (RES_GAIN + FIR_HI*min(1.,max(0.,(vm_eff-17.)/12.))) * (np.asarray(self.innov) @ RES_FIR)

        rhs_y = WY_VEC * R - (WY_FULL @ y_free) + self.y_anchor * DY0_COL
        dut_plan = (K_Y @ rhs_y) + self.prev_dut * K_D2
        if abs_u_prev > 0.6000:
            dut_plan = dut_plan / (1.0 + 0.12000 * (abs_u_prev - 0.6000) ** 2)

        dut_max = DU_MAX * _dpsi(self.prev_u)
        ut_traj = self.prev_ut + np.cumsum(dut_plan)
        if float(np.max(np.abs(ut_traj))) > UT_MAX or float(np.max(np.abs(dut_plan))) > dut_max:
            Q_mat = w0 * Q_TAB[i0] + w1 * Q_TAB[i0 + 1]
            L_max = w0 * LMAX_TAB[i0] + w1 * LMAX_TAB[i0 + 1]
            rhs_full = Q_mat @ dut_plan
            lr = 1.0 / max(1e-4, L_max)
            d_pg = _project_dut(dut_plan, self.prev_ut, dut_max)
            d_mom = d_pg.copy()
            for it_pg in range(8):
                d_new = _project_dut(d_mom - lr * ((Q_mat @ d_mom) - rhs_full), self.prev_ut, dut_max)
                d_mom = d_new + (it_pg / (it_pg + 3.0)) * (d_new - d_pg)
                d_pg = d_new
            dut_plan = d_pg

        u_cmd = _psi_inv(self.prev_ut + float(dut_plan[0]))
        u_cmd = max(max(-2.0, self.prev_u - DU_MAX), min(min(2.0, self.prev_u + DU_MAX), u_cmd))
        ut_applied = _psi(u_cmd)
        dut_applied = ut_applied - self.prev_ut

        self.raw_next += float(gu[0] * dut_applied)
        self.last_y_pred = float(y_free[0] + gu[0] * dut_applied)
        self.dut_hist.append(dut_applied)
        self.dut_hist.pop(0)
        self.drl_hist.append(dr_now)
        self.drl_hist.pop(0)

        self.prev_u, self.prev_ut, self.prev_dut = u_cmd, ut_applied, dut_applied
        return float(u_cmd)
