

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCriticDWQ
from rsl_rl.storage import RolloutStorageDWQ

class DWQPPO:
    actor_critic: ActorCriticDWQ
    def __init__(self,
                 actor_critic,
                 mirror_obs, 
                 mirror_action,
                 using_mirror_loss = False,
                 using_mirror_dup = False,
                 update_estnn_separate = False,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 surrogate_loss_coef=1.0,
                 estimation_loss_coef={},
                 est_obs_loss_coef=1.0,
                 kl_loss_coef=1.0,
                 entropy_coef=0.0,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 min_std=None,
                 beta_vae = 1.0,
                 bootstrap=False,
                 ):

        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.min_std = min_std   

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later   
            
        # Optimizer for policy and discriminator.
        params = [{'params': self.actor_critic.parameters(), 'name': 'actor_critic'},]
        self.optimizer = optim.Adam(params, lr=learning_rate)
        self.transition = RolloutStorageDWQ.Transition()
        # for param in self.actor_critic.parameters():
        #     print(param, "shape:",param.shape)

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.surrogate_loss_coef = surrogate_loss_coef
        self.estimation_loss_coef = estimation_loss_coef
        self.est_obs_loss_coef = est_obs_loss_coef
        self.kl_loss_coef = kl_loss_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.beta_vae = beta_vae
        self.bootstrap = bootstrap
        self.update_estnn_separate = update_estnn_separate
        self.mirror_obs = mirror_obs
        self.mirror_action = mirror_action
        self.using_mirror_dup = using_mirror_dup
        self.using_mirror_loss = using_mirror_loss
        true_count = sum([
            self.using_mirror_loss,
            self.using_mirror_dup
        ])
        if true_count > 1:
            raise ValueError(
                f"Only one of using_mirror_nn, using_mirror_loss, using_mirror_dup can be True, but got {true_count} True values."
            )
    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, proprio_obs_shape, history_step):
        self.storage = RolloutStorageDWQ(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, proprio_obs_shape, history_step, self.device)

    def act(self, proprio_obs, actor_obs, critic_obs, bootstrap, ISbootstrap):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        aug_actor_obs, aug_critic_obs = actor_obs.detach(), critic_obs.detach()
        self.transition.actions = self.actor_critic.act(aug_actor_obs,aug_critic_obs,bootstrap,ISbootstrap)[0].detach()
        self.transition.values = self.actor_critic.evaluate(aug_critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = actor_obs
        self.transition.critic_observations = critic_obs
        self.transition.proprio_obs = proprio_obs.detach()
        self.transition.bootstrap = bootstrap.detach()
        
        return self.transition.actions
    
    def process_env_step(self, rewards, dones, infos, next_proprio_obs):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        self.transition.next_proprio_obs = next_proprio_obs.detach()
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)

        not_done_idxs = (dones == False).nonzero().squeeze()

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
    
    def compute_returns(self, last_critic_obs):
        aug_last_critic_obs = last_critic_obs.detach()
        last_values = self.actor_critic.evaluate(aug_last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_estimation_loss={}
        for k,v in self.estimation_loss_coef.items():
            mean_estimation_loss[k] = 0
        mean_obs_loss = 0
        mean_kl_loss = 0
        mean_boot_pro = 0
        mean_mirror_act_loss = 0
        
        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for sample in generator:

            proprio_obs_batch, next_proprio_obs_batch, actor_obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
                old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch, bootstrap_batch = sample
            est_actor_obs_batch = actor_obs_batch.clone()
            batch_size = critic_obs_batch.shape[0]
            if self.using_mirror_dup:
                actor_obs_batch = torch.cat((actor_obs_batch,
                                        self.mirror_obs.mirror(actor_obs_batch),
                                        ),dim=1)
                old_actions_log_prob_batch = torch.cat((old_actions_log_prob_batch,
                                        self.mirror_action.mirror(old_actions_log_prob_batch).abs(),
                                        ),dim=1)
                advantages_batch = advantages_batch.repeat(2,1)
                old_mu_batch = torch.cat((old_mu_batch,
                                            self.mirror_action.mirror(old_mu_batch),
                                            ),dim=1)
                old_sigma_batch = torch.cat((old_sigma_batch,
                                            self.mirror_action.mirror(old_sigma_batch).abs(),
                                            ),dim=1)
            aug_next_proprio_obs_batch = next_proprio_obs_batch.detach()
            aug_bootstrap_batch = bootstrap_batch.detach()
            aug_actor_obs_batch = actor_obs_batch.detach()
            aug_critic_obs_batch = critic_obs_batch.detach()
            _,est_state = self.actor_critic.act(aug_actor_obs_batch, aug_critic_obs_batch, aug_bootstrap_batch, self.bootstrap, with_torch_nograd=self.update_estnn_separate, masks=masks_batch, hidden_states=hid_states_batch[0])
            est_state_new = [est[:batch_size] for est in est_state]
            estimation, latent, latent_mu, latent_logvar = est_state_new
            est_next_proprio_obs = self.actor_critic.state_estimator.autoencdoer(torch.cat((estimation, latent),dim=-1))
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            value_batch = self.actor_critic.evaluate(aug_critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            # KL
            if self.desired_kl != None and self.schedule == 'adaptive':
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                    kl_mean = torch.mean(kl)

                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                            1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()
            
            # Compute fundamental loss.
            loss = (
                self.surrogate_loss_coef * surrogate_loss +
                self.value_loss_coef * value_loss -
                self.entropy_coef * entropy_batch.mean())
            
            boot_pro = aug_bootstrap_batch.float()
            
            if self.update_estnn_separate:
                estimation_loss_dict, est_obs_loss, kl_loss =  self.actor_critic.state_estimator.update(
                                                        est_actor_obs_batch, aug_next_proprio_obs_batch, aug_critic_obs_batch,
                                                        self.estimation_loss_coef, self.est_obs_loss_coef, self.kl_loss_coef, 
                                                        self.beta_vae,self.learning_rate)
            else:
                # compute context-aid estimator loss: est loss + est_obs_loss + KL_loss           
                estimation_loss_dict = {}
                keys = list(self.estimation_loss_coef.keys())
                for i in range(len(self.actor_critic.state_estimator_output_dims)):
                    if i==0:
                        est_start_index = 0
                    else:
                        est_start_index = sum(self.actor_critic.state_estimator_output_dims[:i])
                    est_end_index = sum(self.actor_critic.state_estimator_output_dims[:i+1])
                    ref_start_index = self.actor_critic.ref_value_idx[i]
                    ref_end_index = self.actor_critic.ref_value_idx[i]+self.actor_critic.state_estimator_output_dims[i]
                    estimation_loss = torch.nn.MSELoss()(estimation[:,est_start_index:est_end_index],
                                                    aug_critic_obs_batch[:,ref_start_index:ref_end_index])
                    estimation_loss_dict[keys[i]] = estimation_loss
                
                weighted_estimation_loss_buf = [estimation_loss_dict[k]*self.estimation_loss_coef[k] for k,_ in estimation_loss_dict.items()]
                total_estimation_loss = torch.sum(torch.tensor(weighted_estimation_loss_buf))   
                ref_next_proprio_obs = aug_next_proprio_obs_batch
                est_obs_loss = torch.nn.MSELoss()(est_next_proprio_obs,
                                                    ref_next_proprio_obs)
                kld = -0.5 * torch.sum(1 + latent_logvar - latent_mu.pow(2) - latent_logvar.exp())    
                kl_loss = self.beta_vae * kld
                loss += total_estimation_loss + est_obs_loss + kl_loss
                

            if self.using_mirror_loss:
                mirror_obs_batch = self.mirror_obs.mirror(aug_actor_obs_batch)
                mirror_action = self.actor_critic.act_inference(mirror_obs_batch)
                action = self.actor_critic.act_inference(aug_actor_obs_batch)
                mirror_ref_action = self.mirror_action.mirror(action)
                mirror_act_loss = torch.nn.MSELoss()(mirror_action, mirror_ref_action)
                loss += 1 * mirror_act_loss
            else:
                mirror_act_loss = torch.zeros(1).to(self.device)
                
            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            if not self.actor_critic.fixed_std and self.min_std is not None:
                self.actor_critic.std.data = self.actor_critic.std.data.clamp(min=self.min_std)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            for key,value in estimation_loss_dict.items():
                mean_estimation_loss[key] += estimation_loss_dict[key].item()
            mean_obs_loss += est_obs_loss.item()
            mean_kl_loss += kl_loss.item()
            mean_boot_pro += boot_pro.mean().item()
            mean_mirror_act_loss +=mirror_act_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        for k,_ in mean_estimation_loss.items():
            mean_estimation_loss[k] /= num_updates
        mean_obs_loss /= num_updates
        mean_kl_loss /= num_updates
        mean_boot_pro /= num_updates
        mean_mirror_act_loss /= num_updates
        loss_dict = {
            "mean_value_loss": mean_value_loss,
            "mean_surrogate_loss": mean_surrogate_loss,
            "mean_obs_loss": mean_obs_loss,
            "mean_kl_loss": mean_kl_loss,
            "mean_boot_pro": mean_boot_pro,
            "mean_mirror_act_loss": mean_mirror_act_loss,
        }
        for k,_ in mean_estimation_loss.items():
            name = "mean_" + k
            loss_dict[name] = mean_estimation_loss[k]
        self.storage.clear()

        return loss_dict
