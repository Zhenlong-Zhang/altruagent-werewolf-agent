# SLA-style v7 training

The source files in this repository are copied byte-for-byte from the reviewed formal training archive for UCLA Slurm job 2831326. The local agent uses a 246-wide player vector, 1,536-wide language representations, two residual attention blocks with 12 heads, and an actor–critic selector. The frontend uses frozen Qwen3-30B-A3B-Instruct-2507 Q4_K_M and Qwen3-Embedding-4B Q4_K_M models. Their weights are not included in the checkpoint.

Formal behavior cloning used 64 training games, 16 validation games, 1,290 training decisions and 10 epochs. PPO then completed 28 updates, each with 8 fresh rollout games and 10 optimization epochs: 224 rollout games, 3,142 learner-bearing environment steps and 4,521 learner decisions. There were 304 unique terminal games in total including BC validation. No unresolved collection failures were recorded.

An independent in-allocation audit verified checkpoint reload, model and source identity, disjoint game splits, cohort lineage, optimizer state and changed trainable parameters. The job completed with exit 0 and elapsed 11h48m03s. The final model was checked against the audited SHA-256 before publication. The earlier diagnostic games and weights are excluded.

## Checkpoint

Download `latest.pt` from [release sla-v7-2831326](https://github.com/Zhenlong-Zhang/altruagent-werewolf-agent/releases/tag/sla-v7-2831326) and verify SHA-256 `beb6ee43f4656e2abc75f5a72aa90d9e78d3230be32011c45c97daa0a36fb86a`. This is a full PyTorch checkpoint containing the selector and critic parameters and optimizer state; obtain the separately distributed frozen language and embedding models, an appropriate inference backend, and the official AltruAgent starter to reproduce the complete system. Use `werewolf_agent.sla_mappo.load_checkpoint` to read the checkpoint in a compatible Python/PyTorch environment.

## Scope and next evaluation

The final checkpoint has not yet been compared against the BC-only checkpoint or incumbent 2264052 on fresh role-balanced games, and live-platform compatibility for this v7 policy has not been verified. Do not interpret training completion as evidence of increased win rate. Compare fixed opponents and matched evaluation conditions first.

Code includes adaptations of MIT-licensed upstream algorithms; see `werewolf_agent/vendor/SOURCES.md` and `werewolf_agent/vendor/MAPPO_LICENSE`. The complete official SDK is distributed separately.
