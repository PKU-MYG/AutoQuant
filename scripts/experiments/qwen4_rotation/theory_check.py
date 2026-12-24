"""Numerical checks of the statements in QWEN4_ROTATION_THEORY.md, in FP64: theory_check.py -> WORK/results/theory.json"""

import json

import torch
from settings import RESULTS

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
out = {}


def rel(a, b):
    return float((a - b).norm() / b.norm())


def orth(n):
    return torch.linalg.qr(torch.randn(n, n))[0]


def hadamard(n):
    h = torch.ones(1, 1)
    while len(h) < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    return h / n**0.5


def norm(x, eps=1e-06):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()


# Lemma 1: S diag(g) R^-1 stays diagonal for monomial matrices with one permutation, and for nothing else that was tried.
d, B = 16, 4
g = torch.sigmoid(torch.randn(200, d))


def offdiag(m):
    return float((m - torch.diag_embed(m.diagonal(dim1=-2, dim2=-1))).norm() / m.norm())


p, a, b = torch.eye(d)[torch.randperm(d)], torch.randn(d), torch.randn(d)
out["lemma1"] = {
    "monomial": offdiag((p * a) @ torch.diag_embed(g) @ torch.linalg.inv(p * b)),
    "hadamard": offdiag(hadamard(d) @ torch.diag_embed(g) @ hadamard(d).T),
    "random_orthogonal": offdiag((q := orth(d)) @ torch.diag_embed(g) @ q.T),
}
r = torch.tensor([[1.0, 1], [1, -1]]) / 2**0.5
x, one = torch.tensor([3.0, 1]), torch.tensor([1.0, 0])
out["lemma1"]["counterexample"] = {"R diag(g) x": (r @ (one * x)).tolist(), "diag(g) R x": (one * (r @ x)).tolist()}

# Lemma 2: which linear maps commute with the grouped norm.
x = torch.randn(500, B, d) * torch.rand(500, B, 1) * 4


def commutes(T):  # T: [B, d, B, d]; the best linear T' is fitted, so that a failure is not a wrong guess of T'
    y, n = norm(torch.einsum("bick,nck->nbi", T, x), 1.0), norm(x, 1.0)
    fit = torch.linalg.lstsq(n.flatten(1), y.flatten(1)).solution
    return rel(n.flatten(1) @ fit, y.flatten(1))


per = [2, 0, 3, 1]
T = torch.zeros(B, d, B, d)
for i, j in enumerate(per):
    T[i, :, j, :] = orth(d)
mix = torch.einsum("bc,ik->bick", orth(B), torch.eye(d))
out["lemma2"] = {
    "copies permuted, each rotated": commutes(T),
    "copies mixed": commutes(mix),
    "one copy scaled by 2": commutes(
        torch.einsum("bc,ik->bick", torch.diag(torch.tensor([1.0, 1, 2, 1])), torch.eye(d))
    ),
}

# Section 5: the error of a transformed layer, its optimum over diagonals and over all matrices.
d, o, n = 64, 96, 20000
scale = torch.exp(torch.randn(d) * 0.8)
mean = torch.randn(d) * scale
X = mean + torch.randn(n, d) @ (orth(d) * torch.exp(torch.randn(d) * 0.7)) * scale
W = torch.randn(o, d) * torch.exp(torch.randn(d) * 0.5)
mu = X.mean(0)
C = torch.cov(X.T, correction=0)
G = W.T @ W
H = hadamard(d) * (torch.randint(0, 2, (d,)) * 2 - 1)


def J(S, m):
    return float((((X - m) @ S.T).square().sum(1).mean()) * (W @ torch.linalg.inv(S)).square().sum())


s, w = C.diagonal().sqrt(), W.norm(dim=0)
diag = H @ torch.diag((w / s).sqrt())


def root(M):
    return (lambda e: e.eigenvectors @ torch.diag(e.eigenvalues.clamp(min=0).sqrt()) @ e.eigenvectors.T)(
        torch.linalg.eigh(M)
    )


R = root(C)
P = torch.linalg.inv(R) @ root(R @ G @ R) @ torch.linalg.inv(R)
values = {
    "orthogonal": J(H, 0 * mu),
    "orthogonal, other matrix": J(orth(d), 0 * mu),
    "centred": J(H, mu),
    "diagonal, not centred": J(H @ torch.diag((w / X.square().mean(0).sqrt()).sqrt()), 0 * mu),
    "diagonal + centred": J(diag, mu),
    "all matrices + centred": J(hadamard(d) @ root(P), mu),
}
out["J"] = {k: v / values["orthogonal"] for k, v in values.items()}
out["J"]["Cauchy-Schwarz value"] = float((s * w).sum() ** 2) / values["orthogonal"]
out["J"]["nuclear-norm value"] = float(torch.linalg.matrix_norm(W @ R, "nuc") ** 2) / values["orthogonal"]
worst = (
    min(J(diag @ torch.diag(torch.exp(0.3 * torch.randn(d))), mu) for _ in range(200)) / values["diagonal + centred"]
)
out["J"]["best of 200 perturbed diagonals / optimum"] = worst
out["J"]["best of 200 perturbed matrices / optimum"] = (
    min(J(hadamard(d) @ root(P) @ (torch.eye(d) + 0.05 * torch.randn(d, d)), mu) for _ in range(200))
    / values["all matrices + centred"]
)


def quantize(v, bits, dim=-1):
    low, high = v.amin(dim, keepdim=True), v.amax(dim, keepdim=True)
    step = (high - low) / (2**bits - 1)
    return low + ((v - low) / step).round() * step


def measured(S, m, wb, ab):
    V, Z = W @ torch.linalg.inv(S), (X[:4000] - m) @ S.T
    return rel((quantize(Z, ab) if ab else Z) @ (quantize(V, wb) if wb else V).T + W @ m, X[:4000] @ W.T) ** 2


names = {
    "orthogonal": (H, 0 * mu),
    "centred": (H, mu),
    "diagonal + centred": (diag, mu),
    "all matrices + centred": (hadamard(d) @ root(P), mu),
}
out["measured"] = {
    f"W{wb or 'fp'}A{ab or 'fp'}": {
        k: measured(S, m, wb, ab) / measured(H, 0 * mu, wb, ab) for k, (S, m) in names.items()
    }
    for wb, ab in ((4, 4), (4, None), (None, 4), (3, 8))
}

# Section 6: statistics in the new coordinates equal the transformed statistics.
S = diag
Xq = X + 0.1 * torch.randn(n, d)
Y = X @ W.T
T = Y + 0.05 * torch.randn(n, o)
omega = torch.rand(n)


def stat(a, b):
    return 2 / n * (a * omega[:, None]).T @ b


Z, Zq = X @ S.T, Xq @ S.T
V = W @ torch.linalg.inv(S)
out["statistics"] = {
    "H": rel(stat(Zq, Zq), S @ stat(Xq, Xq) @ S.T),
    "dXXT": rel(stat(Z - Zq, Zq), S @ stat(X - Xq, Xq) @ S.T),
    "cross": rel(stat(T - Zq @ V.T, Zq), stat(T - Xq @ W.T, Xq) @ S.T),
    "energy": rel((omega[:, None] * (T - Zq @ V.T).square()).sum(0), (omega[:, None] * (T - Xq @ W.T).square()).sum(0)),
}
print(json.dumps(out, indent=1))
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / "theory.json").write_text(json.dumps(out, indent=1))
