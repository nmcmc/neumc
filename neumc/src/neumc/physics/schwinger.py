import torch

from itertools import product
from neumc.utils.batch_function import batch_function
from neumc.physics.u1 import U1GaugeAction


def Hopping(u, device, *, float_dtype=torch.complex64):
    id = torch.eye(2, device=device, dtype=float_dtype)
    pauli = torch.tensor(
        [
            [[0, 1], [1, 0]],
            [[0, -1.0j], [1.0j, 0]],
            [[1, 0], [0, -1]],
        ],
        dtype=float_dtype,
        device=device,
    )
    L = u.shape[-1]
    M = torch.zeros(
        (u.shape[0], 2 * L * L, 2 * L * L), dtype=float_dtype, device=device
    )

    x0 = torch.arange(0, L, device=device)
    x1 = torch.arange(0, L, device=device)

    x0, x1 = torch.meshgrid(x0, x1, indexing="ij")

    x = L * x1 + x0
    y1 = x1
    for sign in (1, -1):
        y0 = x0 + sign
        if sign == 1:
            y0 = torch.where(y0 >= L, y0 - L, y0)
            temp = torch.exp(sign * -1.0j * u[:, 1, x1, x0])
        else:
            y0 = torch.where(y0 < 0, y0 + L, y0)
            temp = torch.exp(sign * -1.0j * u[:, 1, y1, y0])
        y = L * y1 + y0

        assert torch.all(x != y)

        for i, j in product(range(0, 2), range(0, 2)):
            M[:, 2 * y + i, 2 * x + j] = (id + sign * pauli[1])[i, j] * temp

    y0 = x0
    for sign in (1, -1):
        y1 = x1 + sign
        if sign == 1:
            sign_tensor = torch.where(y1 >= L, -1, 1)
            y1 = torch.where(y1 >= L, y1 - L, y1)
            temp = sign_tensor * torch.exp(sign * -1.0j * u[:, 0, x1, x0])
        else:
            sign_tensor = torch.where(y1 < 0, -1, 1)
            y1 = torch.where(y1 < 0, y1 + L, y1)
            temp = sign_tensor * torch.exp(sign * -1.0j * u[:, 0, y1, y0])

        y = L * y1 + y0

        assert torch.all(x != y)

        for i, j in product(range(0, 2), range(0, 2)):
            M[:, 2 * y + i, 2 * x + j] = (id + sign * pauli[0])[i, j] * temp

    return M


def Dirac(u, kappa, device, *, float_dtype=torch.complex64):
    L = u.shape[-1]
    M = torch.zeros(
        (u.shape[0], 2 * L * L, 2 * L * L), dtype=float_dtype, device=device
    )
    M[:, range(2 * L * L), range(2 * L * L)] = 1.0

    return M - kappa * Hopping(u, device, float_dtype=float_dtype)


# %%


class U1FermionAction:
    def __init__(self, kappa):
        self.kappa = kappa

    def __call__(self, cfgs):
        M = Dirac(cfgs, self.kappa, device=cfgs.device)
        return -2 * torch.real(torch.logdet(M))


# %%


class QEDAction:
    def __init__(self, beta, kappa):
        self.beta = beta
        self.kappa = kappa
        self.gauge = U1GaugeAction(beta)
        self.fermionic = U1FermionAction(kappa)

    def __call__(self, cfgs):
        return self.gauge(cfgs) + self.fermionic(cfgs)


def condensate(cfgs, kappa, *, device, float_dtype=torch.complex64):
    (Lx, Ly) = cfgs.shape[-2:]
    dirac = Dirac(cfgs.to(device), kappa, device=device, float_dtype=float_dtype)
    cond = torch.diagonal(torch.linalg.inv(dirac), 0, -1, -2).sum(-1) / (Lx * Ly)
    return torch.real(cond)


def sig(cfgs, kappa, *, device, float_dtype=torch.complex64):
    dirac = Dirac(cfgs.to(device), kappa, device=device, float_dtype=float_dtype)
    return torch.cos(torch.imag(torch.logdet(dirac)))


def calc_condensate(cfgs, *, kappa, batch_size, device, float_dtype=torch.complex64):
    return batch_function(
        cfgs,
        batch_size=batch_size,
        function=lambda cfg: condensate(
            cfg, kappa, device=device, float_dtype=float_dtype
        ),
        device=device,
    )


def calc_sig(cfgs, kappa, batch_size, device, *, float_dtype=torch.complex64):
    return batch_function(
        cfgs,
        batch_size=batch_size,
        function=lambda cfg: sig(cfg, kappa, device=device, float_dtype=float_dtype),
        device=device,
    )
