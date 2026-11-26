# Online CFP in verl (PPO, GRPO)

The hook runs inside the actor's `optimizer_step`. It arms on the first call, while the parameters still equal θ₀,
and then corrects the FSDP2 shards after every optimizer step that was actually taken.

## Install

```bash
pip install -e /path/to/cumulative-fisher-protection
cd "$(python -c 'import verl, os; print(os.path.dirname(os.path.dirname(verl.__file__)))')"
patch -p1 < /path/to/cumulative-fisher-protection/integrations/verl/verl091_fsdp_engine_cfp.patch
```

The patch targets `verl/workers/engine/fsdp/transformer_impl.py` of **verl 0.9.1** and adds 16 lines. When
`CFP_FISHER` is unset, verl behaves exactly as before.

**Other verl versions.** Make the same three changes in the actor's optimizer step:
1. Call `verl_hook.before_step(self.module)` before gradient clipping.
2. Call `verl_hook.after_step()` right after `self.optimizer.step()`.
3. Do **not** call `after_step()` when the step is skipped because of a non-finite gradient norm.

## Run

```bash
export CFP_FISHER=/path/fisher.safetensors   # scripts/estimate_fisher.py on the actor's initial model
export CFP_THETA0=/path/base_model           # the same initial model (safetensors directory)
export CFP_LAMBDA=25.3                       # strength
export CFP_LOG=$RUN_DIR/cfp_log.csv          # optional: displacement norm before/after each update
# export CFP_MODE=uniform                    # equal-norm control (or stepwise)
# export CFP_RESUME_STEP=k                   # when the actor resumes from the step-k checkpoint
python -m verl.trainer.main_ppo ...          # GRPO / PPO as usual, actor strategy fsdp2
```

## Notes

- **Requirements.**
  - The actor must use FSDP2, so its parameters are DTensors.
  - With FSDP1 flat parameters the names do not match the Fisher file, and the hook stops with a `KeyError`.
- **Memory.** Every rank keeps only its own shards of θ₀ and of 1/(1+λf), in pinned CPU memory. Full tensors are
  read from disk one at a time.
- **PPO.** PPO with several mini-batch updates per rollout gets one correction per update.
- **Resuming.**
  - Resuming needs the existing `CFP_LOG`.
  - The hook checks that ‖θ − θ₀‖ equals the value logged at step k, then drops the log rows of steps after k.
- **Scope.** The patch covers the bf16 path without a GradScaler, which is the one verl uses for these models.
