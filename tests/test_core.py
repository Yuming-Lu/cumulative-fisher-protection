"""Unit tests of the CFP map, the Fisher estimator, the solvers and the optimizer integration (CPU, seconds)."""
import copy
import math

import pytest
import torch

from cfp import (DiagonalCFP, LowRankCFP, add_fisher_penalty_grad_, cfp_retract, collect_scores, estimate_diag_fisher,
                 min_ratio, remaining_ratio, response_logprob, solve_strength, uniform_retract)

torch.manual_seed(0)


# ----------------------------------------------------------------------------- a tiny causal LM
class TinyLM(torch.nn.Module):
    def __init__(self, vocab=11, dim=6):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.mix = torch.nn.Linear(dim, dim)
        self.head = torch.nn.Linear(dim, vocab)

    def forward(self, input_ids, use_cache=False):
        h = torch.tanh(self.mix(self.emb(input_ids).cumsum(1)))
        return self.head(h)


def _anchors(n=5, L=7, vocab=11):
    out = []
    for i in range(n):
        ids = torch.randint(0, vocab, (L,)).tolist()
        k = 2 + i % 3
        out.append({"input_ids": ids, "response_mask": [0] * k + [1] * (L - k)})
    return out


# ----------------------------------------------------------------------------- the map
def test_closed_form_is_the_proximal_minimizer():
    u, f, lam = torch.randn(50, dtype=torch.float64), torch.rand(50, dtype=torch.float64), 3.7
    z = u / (1 + lam * f)
    # gradient of 1/2||z-u||^2 + lam/2 z^T diag(f) z vanishes at z, and z = (I + lam F)^{-1} u
    assert torch.allclose(z - u + lam * f * z, torch.zeros_like(z), atol=1e-12)
    assert torch.allclose(z, torch.linalg.solve(torch.eye(50, dtype=torch.float64) + lam * torch.diag(f), u))


def test_lowrank_woodbury_matches_dense_inverse():
    N, D, lam = 6, 40, 2.5
    psi = torch.randn(N, D, dtype=torch.float64)
    solver = LowRankCFP(psi, lam)
    u = torch.randn(D, dtype=torch.float64)
    dense = torch.linalg.solve(torch.eye(D, dtype=torch.float64) + lam * psi.T @ psi / N, u)
    assert torch.allclose(solver.solve(u), dense, atol=1e-10)


def test_cumulative_drift_is_bounded_and_stepwise_is_not():
    """Constant proposal d per update: CFP's displacement converges to d/(lam f) (Proposition 2);
    the stepwise correction grows linearly."""
    lam, f, d, T = 2.0, 0.5, 0.1, 400
    for mode, expect in (("cumulative", d / (lam * f)), ("stepwise", T * d / (1 + lam * f))):
        w = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        opt = torch.optim.SGD([w], lr=1.0)
        DiagonalCFP([("w", w)], {"w": torch.tensor([f])}, lam, mode=mode).attach(opt)
        for _ in range(T):
            w.grad = torch.tensor([-d], dtype=torch.float64)
            opt.step()
        got = w.detach().item()
        assert math.isclose(got, expect, rel_tol=1e-6), (mode, got, expect)


def test_attach_runs_once_per_real_step_and_matches_formula():
    model = TinyLM()
    named = list(model.named_parameters())
    fisher = {n: torch.rand_like(p) for n, p in named}
    theta0 = {n: p.detach().clone() for n, p in named}
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    cfp = DiagonalCFP(named, fisher, 5.0)
    cfp.attach(opt)
    for step in range(3):
        opt.zero_grad()
        model(torch.tensor([[1, 2, 3]])).sum().backward()
        # what Adam alone would produce from the current point
        shadow = TinyLM()
        shadow.load_state_dict(model.state_dict())
        opt2 = torch.optim.Adam(shadow.parameters(), lr=1e-2)
        opt2.load_state_dict(copy.deepcopy(opt.state_dict()))  # no shared moment tensors
        for p, q in zip(model.parameters(), shadow.parameters()):
            q.grad = p.grad.clone()
        opt2.step()
        opt.step()
        for (n, p), q in zip(named, shadow.parameters()):
            want = theta0[n] + (q.detach() - theta0[n]) / (1 + 5.0 * fisher[n])
            assert torch.allclose(p.detach(), want, atol=1e-6), n
    assert cfp.steps == 3


def test_uniform_control_matches_cfp_norm():
    w = torch.nn.Parameter(torch.zeros(20))
    fisher = {"w": torch.rand(20)}
    cfp = DiagonalCFP([("w", w)], fisher, 3.0, mode="uniform")
    with torch.no_grad():
        w.add_(torch.randn(20))
    target = float((w.detach() / (1 + 3.0 * fisher["w"])).norm())
    cfp.apply()
    assert math.isclose(float(w.detach().norm()), target, rel_tol=1e-6)


def test_theta0_checks():
    w = torch.nn.Parameter(torch.ones(4))
    with pytest.raises(ValueError):  # parameters must equal the given theta0 at creation
        DiagonalCFP([("w", w)], {"w": torch.ones(4)}, 1.0, theta0={"w": torch.zeros(4)})
    DiagonalCFP([("w", w)], {"w": torch.ones(4)}, 1.0, theta0={"w": torch.zeros(4)}, check_theta0=False)
    with pytest.raises(KeyError):
        DiagonalCFP([("w", w)], {"v": torch.ones(4)}, 1.0)
    with pytest.raises(ValueError):  # bf16 storage only if exact
        DiagonalCFP([("w", w)], {"w": torch.ones(4)}, 1.0, theta0={"w": torch.full((4,), 1 + 1e-6)},
                    theta0_dtype=torch.bfloat16, check_theta0=False)


def test_attach_rejects_foreign_optimizer():
    w, v = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(3))
    cfp = DiagonalCFP([("w", w)], {"w": torch.ones(3)}, 1.0)
    with pytest.raises(ValueError):
        cfp.attach(torch.optim.SGD([v], lr=0.1))


# ----------------------------------------------------------------------------- Fisher
def test_fisher_is_mean_of_squared_per_sequence_scores():
    model = TinyLM()
    anchors = _anchors()
    fisher, n = estimate_diag_fisher(model, anchors)
    assert n == len(anchors)
    named = list(model.named_parameters())
    manual = {k: torch.zeros_like(p) for k, p in named}
    for a in anchors:
        s = response_logprob(model, torch.tensor([a["input_ids"]]), torch.tensor([a["response_mask"]]))
        grads = torch.autograd.grad(s, [p for _, p in named])
        for (k, _), g in zip(named, grads):
            manual[k] += g.square() / len(anchors)
    for k in manual:
        assert torch.allclose(fisher[k], manual[k], atol=1e-6), k
    # the score covers response tokens only: changing a prompt-only position's target does not matter
    psi = collect_scores(model, anchors)
    assert psi.shape == (len(anchors), sum(p.numel() for _, p in named))
    flat = torch.cat([fisher[k].flatten() for k, _ in named])
    assert torch.allclose(flat, psi.square().mean(0), atol=1e-6)  # diag(Psi^T Psi / N)


def test_score_excludes_prompt_tokens():
    model = TinyLM()
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    a = response_logprob(model, ids, torch.tensor([[0, 0, 0, 1, 1]]))
    logits = model(ids)
    lp = torch.log_softmax(logits.float(), -1)
    manual = lp[0, 2, 6] + lp[0, 3, 7]
    assert torch.allclose(a, manual, atol=1e-6)


# ----------------------------------------------------------------------------- post-hoc and penalty
def test_posthoc_strength_hits_target_ratio():
    theta0 = {"a": torch.zeros(100), "b": torch.zeros(30)}
    thetaT = {"a": torch.randn(100), "b": torch.randn(30)}
    fisher = {"a": torch.rand(100), "b": torch.rand(30)}
    delta = {n: thetaT[n] - theta0[n] for n in thetaT}
    rs = [remaining_ratio(delta, fisher, c) for c in (0, 0.1, 1, 10, 100)]
    assert rs[0] == pytest.approx(1.0) and all(x >= y for x, y in zip(rs, rs[1:]))
    c, r = solve_strength(delta, fisher, 0.25)
    assert abs(r - 0.25) < 1e-4
    new = cfp_retract(theta0, thetaT, fisher, c)
    num = sum(float((new[n] - theta0[n]).square().sum()) for n in new)
    den = sum(float(d.square().sum()) for d in delta.values())
    assert math.sqrt(num / den) == pytest.approx(r, abs=1e-5)
    uni = uniform_retract(theta0, thetaT, r)
    assert math.sqrt(sum(float(v.square().sum()) for v in uni.values()) / den) == pytest.approx(r, abs=1e-6)


def test_posthoc_unreachable_target():
    delta = {"a": torch.tensor([1.0, 1.0])}
    fisher = {"a": torch.tensor([0.0, 1.0])}  # half the displacement sits where f = 0
    assert min_ratio(delta, fisher) == pytest.approx(math.sqrt(0.5))
    with pytest.raises(ValueError):
        solve_strength(delta, fisher, 0.5)


def test_loss_level_penalty_gradient():
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    w.grad = torch.zeros(2)
    pen = add_fisher_penalty_grad_([("w", w)], {"w": torch.zeros(2)}, {"w": torch.tensor([0.5, 2.0])}, beta=3.0)
    assert torch.allclose(w.grad, torch.tensor([1.5, 12.0]))
    assert pen == pytest.approx(0.5 * 3.0 * (0.5 * 1 + 2.0 * 4))
