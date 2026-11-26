"""Integration tests on tiny randomly initialized models (CPU): the Hugging Face Trainer callback and the verl hook."""
import importlib
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")


def _tiny_llama():
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg)


class _Data(torch.utils.data.Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        ids = torch.randint(0, 64, (12,), generator=g)
        return {"input_ids": ids, "attention_mask": torch.ones(12, dtype=torch.long), "labels": ids.clone()}


def test_hf_trainer_callback(tmp_path):
    from cfp.integrations.hf import CFPCallback

    model = _tiny_llama()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    theta0 = {n: p.detach().clone() for n, p in named}
    frozen = "model.layers.0.mlp.up_proj.weight"   # f -> infinity: must stay at theta0
    fisher = {n: torch.full_like(p, 1e30) if n == frozen else torch.zeros_like(p) for n, p in named}
    cb = CFPCallback(fisher, lam=1.0)
    args = transformers.TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=2,
                                          gradient_accumulation_steps=2, max_steps=3, learning_rate=1e-2,
                                          report_to=[], save_strategy="no", logging_steps=1, use_cpu=True)
    trainer = transformers.Trainer(model=model, args=args, train_dataset=_Data(), callbacks=[cb])
    trainer.train()
    assert cb.cfp.steps == trainer.state.global_step == 3      # once per optimizer update, not per micro-batch
    params = dict(model.named_parameters())
    assert torch.equal(params[frozen].detach(), theta0[frozen])
    moved = [n for n in theta0 if n != frozen and not torch.equal(params[n].detach(), theta0[n])]
    assert moved, "f = 0 coordinates must move freely"
    assert "disp_after" in cb.cfp.last_stats and cb.cfp.last_stats["step"] == 3


def test_verl_hook_arm_apply_and_resume(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    model = _tiny_llama()
    with torch.no_grad():  # make theta0 exactly representable in bf16, like a released bf16 checkpoint
        for p in model.parameters():
            p.copy_(p.bfloat16().float())
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    base = tmp_path / "base"
    base.mkdir()
    save_file({n: p.detach().bfloat16().contiguous() for n, p in named}, str(base / "model.safetensors"))
    fisher = {n: torch.rand_like(p) for n, p in named}
    save_file({n: v.contiguous() for n, v in fisher.items()}, str(tmp_path / "fisher.safetensors"))
    log = tmp_path / "cfp_log.csv"
    for k, v in dict(CFP_FISHER=str(tmp_path / "fisher.safetensors"), CFP_THETA0=str(base), CFP_LAMBDA="4.0",
                     CFP_LOG=str(log)).items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CFP_RESUME_STEP", raising=False)
    import cfp.integrations.verl_hook as hook
    hook = importlib.reload(hook)

    theta0 = {n: p.detach().clone() for n, p in named}
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(2):
        hook.before_step(model)
        opt.zero_grad()
        model(input_ids=torch.tensor([[1, 2, 3, 4]]), labels=torch.tensor([[1, 2, 3, 4]])).loss.backward()
        pre = {n: p.detach().clone() for n, p in named}
        opt.step()
        raw = {n: p.detach().clone() for n, p in named}
        hook.after_step()
        for n, p in named:
            want = theta0[n] + (raw[n] - theta0[n]) / (1 + 4.0 * fisher[n])
            assert torch.allclose(p.detach(), want, atol=1e-6), n
        assert not all(torch.equal(pre[n], dict(named)[n].detach()) for n in pre)
    rows = log.read_text().splitlines()
    assert rows[0] == "step,disp_before,disp_after,ratio" and len(rows) == 3

    # resume at step 2 from the same parameters: the norm check passes and the log is kept
    monkeypatch.setenv("CFP_RESUME_STEP", "2")
    hook = importlib.reload(hook)
    hook.before_step(model)
    assert hook._STATE.cfp.steps == 2
    # a wrong checkpoint (or a misaligned theta0) fails the check
    with torch.no_grad():
        next(model.parameters()).add_(0.1)
    hook = importlib.reload(hook)
    with pytest.raises(RuntimeError):
        hook.before_step(model)


def test_verl_hook_off_without_env(monkeypatch):
    monkeypatch.delenv("CFP_FISHER", raising=False)
    import cfp.integrations.verl_hook as hook
    hook = importlib.reload(hook)
    assert hook.module_if_enabled() is None
    hook.before_step(torch.nn.Linear(2, 2))
    hook.after_step()
    assert hook._STATE is None
