import torch


def orthogonalize(M):
    """Orthogonalize a single matrix. Credit for coefficients to @YouJiacheng and @leloykun."""
    abc_list = [
        (3955 / 1024, -8306 / 1024, 5008 / 1024),
        (3735 / 1024, -6681 / 1024, 3463 / 1024),
        (3799 / 1024, -6499 / 1024, 3211 / 1024),
        (4019 / 1024, -6385 / 1024, 2906 / 1024),
        (2677 / 1024, -3029 / 1024, 1162 / 1024),
        (2172 / 1024, -1833 / 1024, 682 / 1024),
    ]
    transpose = M.shape[-1] > M.shape[-2]
    if transpose:
        M = M.mT
    M = M / (torch.norm(M) + 1e-12)
    for a, b, c in abc_list:
        A = M.mT @ M
        I = torch.eye(A.shape[0], dtype=M.dtype)
        M = M @ (a * I + b * A + c * A @ A)
    if transpose:
        M = M.mT
    return M

def dualize_linear(M):
    d_out, d_in = M.shape[-2:]
    return orthogonalize(M) * (d_out / d_in) ** 0.5