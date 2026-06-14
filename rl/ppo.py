from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    rollout_steps: int = 2048      
    gamma: float = 0.99            
    gae_lambda: float = 0.95       

    lr: float = 3e-4
    n_epochs: int = 10             
    n_minibatches: int = 4         
    clip_eps: float = 0.2          
    vf_coef: float = 0.5           
    ent_coef: float = 0.01         
    max_grad_norm: float = 0.5     

    clip_vloss: bool = True

    norm_adv: bool = True

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class RolloutBuffer:
    def __init__(self, capacity, obs_shape, n_actions, device):
        self.capacity = capacity
        self.device = device
        self.n_actions = n_actions

        self.obs = torch.zeros((capacity, *obs_shape), dtype=torch.float32, device=device)
        self.actions = torch.zeros(capacity, dtype=torch.long, device=device)
        self.logprobs = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.rewards = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.values = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.dones = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.masks = torch.ones((capacity, n_actions), dtype=torch.bool, device=device)

        self.advantages = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.returns = torch.zeros(capacity, dtype=torch.float32, device=device)

        self.ptr = 0

    def add(self, obs, action, logprob, reward, value, done, mask):
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.logprobs[i] = logprob
        self.rewards[i] = reward
        self.values[i] = value
        self.dones[i] = done
        self.masks[i] = mask
        self.ptr += 1

    def reset(self):
        self.ptr = 0


class PPO:
    def __init__(self, actor_critic, env, obs_shape, n_actions, config=None):
        self.cfg = config or PPOConfig()
        self.net = actor_critic.to(self.cfg.device)
        self.env = env
        self.obs_shape = obs_shape
        self.n_actions = n_actions

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, eps=1e-5)
        self.buffer = RolloutBuffer(
            self.cfg.rollout_steps, obs_shape, n_actions, self.cfg.device
        )

    def _distribution(self, logits, mask):
        masked = logits.masked_fill(~mask, float("-inf"))
        return torch.distributions.Categorical(logits=masked)

    def _to_tensor(self, obs):
        return torch.as_tensor(obs, dtype=torch.float32, device=self.cfg.device)

    def _get_mask(self, info):
        if "action_mask" in info:
            m = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=self.cfg.device)
        else:
            m = torch.ones(self.n_actions, dtype=torch.bool, device=self.cfg.device)
        return m

    @torch.no_grad()
    def _collect_rollout(self, obs, done, info):
        self.buffer.reset()
        self.net.eval()

        for _ in range(self.cfg.rollout_steps):
            obs_t = self._to_tensor(obs)
            mask = self._get_mask(info)

            logits, value = self.net(obs_t.unsqueeze(0))
            value = value.flatten()[0]
            dist = self._distribution(logits.squeeze(0), mask)

            action = dist.sample()
            logprob = dist.log_prob(action)

            next_obs, reward, terminated, truncated, next_info = self.env.step(action.item())
            next_done = float(terminated or truncated)

            self.buffer.add(obs_t, action, logprob, reward, value, done, mask)

            obs, done, info = next_obs, next_done, next_info
            if terminated or truncated:
                obs, info = self.env.reset()
                done = 0.0

        return obs, done, info

    @torch.no_grad()
    def _compute_gae(self, last_obs, last_done):
        last_value = self.net(self._to_tensor(last_obs).unsqueeze(0))[1].flatten()[0]

        adv = 0.0
        for t in reversed(range(self.cfg.rollout_steps)):
            if t == self.cfg.rollout_steps - 1:
                next_value = last_value
                next_nonterminal = 1.0 - last_done
            else:
                next_value = self.buffer.values[t + 1]
                next_nonterminal = 1.0 - self.buffer.dones[t + 1]

            delta = (
                self.buffer.rewards[t]
                + self.cfg.gamma * next_value * next_nonterminal
                - self.buffer.values[t]
            )
            adv = delta + self.cfg.gamma * self.cfg.gae_lambda * next_nonterminal * adv
            self.buffer.advantages[t] = adv

        self.buffer.returns = self.buffer.advantages + self.buffer.values

    def _update(self):
        self.net.train()
        cfg = self.cfg
        batch_size = cfg.rollout_steps
        minibatch_size = batch_size // cfg.n_minibatches
        indices = np.arange(batch_size)

        b_obs = self.buffer.obs
        b_actions = self.buffer.actions
        b_logprobs = self.buffer.logprobs
        b_advantages = self.buffer.advantages
        b_returns = self.buffer.returns
        b_values = self.buffer.values
        b_masks = self.buffer.masks

        stats = {"pg_loss": 0.0, "vf_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
        n_updates = 0

        for _ in range(cfg.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, minibatch_size):
                mb = indices[start:start + minibatch_size]

                logits, new_values = self.net(b_obs[mb])
                new_values = new_values.flatten()
                dist = self._distribution(logits, b_masks[mb])
                new_logprobs = dist.log_prob(b_actions[mb])
                entropy = dist.entropy().mean()

                logratio = new_logprobs - b_logprobs[mb]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()

                mb_adv = b_advantages[mb]
                if cfg.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                if cfg.clip_vloss:
                    v_unclipped = (new_values - b_returns[mb]) ** 2
                    v_clipped = b_values[mb] + torch.clamp(
                        new_values - b_values[mb], -cfg.clip_eps, cfg.clip_eps
                    )
                    v_clipped = (v_clipped - b_returns[mb]) ** 2
                    vf_loss = 0.5 * torch.max(v_unclipped, v_clipped).mean()
                else:
                    vf_loss = 0.5 * ((new_values - b_returns[mb]) ** 2).mean()

                loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                stats["pg_loss"] += pg_loss.item()
                stats["vf_loss"] += vf_loss.item()
                stats["entropy"] += entropy.item()
                stats["approx_kl"] += approx_kl.item()
                n_updates += 1

        for k in stats:
            stats[k] /= n_updates
        return stats

    def learn(self, total_timesteps, log_every=1):
        obs, info = self.env.reset()
        done = 0.0

        n_iterations = total_timesteps // self.cfg.rollout_steps

        for it in range(1, n_iterations + 1):
            obs, done, info = self._collect_rollout(obs, done, info)
            self._compute_gae(obs, done)
            stats = self._update()

            if log_every and it % log_every == 0:
                steps = it * self.cfg.rollout_steps
                print(
                    f"iter {it:4d} | steps {steps:8d} | "
                    f"pg_loss {stats['pg_loss']:+.4f} | "
                    f"vf_loss {stats['vf_loss']:.4f} | "
                    f"entropy {stats['entropy']:.4f} | "
                    f"approx_kl {stats['approx_kl']:.4f}"
                )

        return self.net
