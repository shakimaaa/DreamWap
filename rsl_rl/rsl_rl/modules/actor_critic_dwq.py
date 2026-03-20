

import numpy as np

import torch
import torch.nn as nn
from torch.distributions import Normal
from .state_estimator import State_Estimator

class ActorCriticDWQ(nn.Module):
    is_recurrent = False
    def __init__(self,  num_actor_obs,
                        num_critic_obs,
                        num_actions,
                        actor_hidden_dims=[256, 128, 64],
                        critic_hidden_dims=[512, 256, 128],
                        state_estimator_input_dims = 270,
                        state_estimator_output_dims = [3, 4, 1],
                        latent_output_dims = 16,
                        state_estimator_dims = [128, 64],
                        auto_encoder_input_dims = 19,
                        auto_encoder_output_dims = 45,
                        auto_encoder_dims = [64, 128],
                        ref_value_idx = [45, 90, 94],
                        activation='elu',
                        init_noise_std=1.0,
                        fixed_std=False,
                        **kwargs):
        if kwargs:
            print("ActorCriticDWQ.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super(ActorCriticDWQ, self).__init__()
        self.activation = activation
        activation = get_activation(activation)

        mlp_input_dim_a = num_actor_obs
        mlp_input_dim_c = num_critic_obs

        # Policy
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

        # Value function
        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")
        self.ref_value_idx = [sum(ref_value_idx[:i+1]) for i in range(len(ref_value_idx))]
        self.state_estimator = State_Estimator(enc_input=state_estimator_input_dims,
                                               num_estimation=state_estimator_output_dims,
                                               ref_value_idx=self.ref_value_idx,
                                               num_latent=latent_output_dims,
                                               enc_hidden_dims=state_estimator_dims,
                                               autoenc_input=auto_encoder_input_dims,
                                               autoenc_output=auto_encoder_output_dims,
                                               autoenc_hidden_dims=auto_encoder_dims,
                                               activation=self.activation)
        
        self.num_proprio_obs = auto_encoder_output_dims
        
        # Action noise
        self.fixed_std = fixed_std
        std = init_noise_std * torch.ones(num_actions)
        mean = torch.zeros(num_actions)
        self.std = torch.tensor(std) if fixed_std else nn.Parameter(std)
        self.distribution = Normal(mean, std)
        # disable args validation for speedup
        Normal.set_default_validate_args = False
        self.state_estimator_output_dims = state_estimator_output_dims


    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]


    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        mean = self.actor(observations)
        std = self.std.to(mean.device)
        self.distribution = Normal(mean, mean*0. + std)

    def act(self, observations, critic_obs, bootstrap, ISbootstrap, with_torch_nograd=True, **kwargs):
        estimation, z, latent_mu, latent_logvar = self.state_estimator.sample(observations,critic_obs, bootstrap, ISbootstrap, with_torch_nograd=with_torch_nograd)
        current_observation = observations[..., -self.num_proprio_obs:]
        actor_input = torch.cat((estimation,z,current_observation),dim=-1)
        self.update_distribution(actor_input)
        return self.distribution.sample(), [estimation, z, latent_mu, latent_logvar]
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        est, z = self.state_estimator.forward(observations)
        current_observation = observations[..., -self.num_proprio_obs:]
        actor_input = torch.cat((est,z,current_observation),dim=-1)
        actions_mean = self.actor(actor_input)
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value

def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None