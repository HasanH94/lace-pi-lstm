"""Continuous-time PI-LSTM residual block, eqs. (86)-(87).

z = col(x, h, 1);  f, i, o = sig(W^T z),  g = tanh(W_g^T z)
psi_c = f*c + i*g,  psi_h = o*tanh(psi_c)
c' = -b_c c + b_c psi_c,   h' = -b_h h + b_h psi_h,   y = W_h^T psi_h
The output Jacobian with respect to the weights is evaluated at the current
recurrent state (state held fixed), as in the PI-LSTM literature.
Weight vector ordering: [Wg, Wi, Wf, Wo, Wh] flattened column-major.
"""
import numpy as np


def _sig(a):
    return 1.0 / (1.0 + np.exp(-a))


class LSTMBlock:
    def __init__(self, nin, nout, nh, bc, bh, wbox, rng, wh_init=0.0):
        self.nin, self.nout, self.nh = nin, nout, nh
        self.bc, self.bh = bc, bh
        l1 = nin + nh + 1
        self.shapes = [(l1, nh)] * 4 + [(nh, nout)]
        sizes = [a * b for a, b in self.shapes]
        self.offs = np.cumsum([0] + sizes)
        self.nw = int(self.offs[-1])
        w = rng.uniform(-1.0, 1.0, self.nw)
        w[self.offs[4]:] = rng.uniform(-wh_init, wh_init, self.nw - self.offs[4])   # small output layer
        self.w = np.clip(w, -wbox, wbox)
        self.wbox = wbox

    def mats(self, w=None):
        w = self.w if w is None else w
        out = []
        for k, (a, b) in enumerate(self.shapes):
            out.append(w[self.offs[k]:self.offs[k + 1]].reshape((a, b), order="F"))
        return out

    def forward(self, x, c, h, w=None, jac=False):
        Wg, Wi, Wf, Wo, Wh = self.mats(w)
        z = np.concatenate([x, h, [1.0]])
        f = _sig(Wf.T @ z)
        i = _sig(Wi.T @ z)
        o = _sig(Wo.T @ z)
        g = np.tanh(Wg.T @ z)
        pc = f * c + i * g
        tpc = np.tanh(pc)
        ph = o * tpc
        y = Wh.T @ ph
        cdot = -self.bc * c + self.bc * pc
        hdot = -self.bh * h + self.bh * ph
        if not jac:
            return y, cdot, hdot
        # dy/dW: y_m = sum_j Wh[j,m] ph_j
        dph_dpc = o * (1 - tpc ** 2)
        base = lambda gate_d: (Wh.T * (dph_dpc * gate_d)[None, :])  # (nout, nh)
        # d pc / d Wg[:,j] = i_j (1-g_j^2) z ; etc.
        Jg = np.kron(base(i * (1 - g ** 2)), z[None, :])     # (nout, nh*l1) ordering j-major
        Ji = np.kron(base(g * i * (1 - i)), z[None, :])
        Jf = np.kron(base(c * f * (1 - f)), z[None, :])
        Jo = np.kron(Wh.T * (tpc * o * (1 - o))[None, :], z[None, :])
        Jh = np.kron(np.eye(self.nout), ph[None, :])          # column-major Wh (nh, nout)
        J = np.hstack([Jg, Ji, Jf, Jo, Jh])
        return y, cdot, hdot, J
