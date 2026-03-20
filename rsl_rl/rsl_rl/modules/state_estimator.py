import torch.nn as nn
import torch
from torch.distributions import Normal
from ..utils.utils import get_activation
import torch.optim as optim

class State_Estimator(nn.Module):
    def __init__(self, 
        enc_input = 270,
        num_estimation=[3,4,1],
        ref_value_idx = [45, 90, 94],
        num_latent=16,
        enc_hidden_dims=[256,128],
        autoenc_input = 270,
        autoenc_output = 19,
        autoenc_hidden_dims=[256,128],
        activation='elu',
        learning_rate=1e-3,
        max_grad_norm=10.0,
        **kwargs):
        
        if kwargs:
            print("State_Estimator.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))

        super(State_Estimator, self).__init__()
        
        activation = get_activation(activation)

        #encoder
        encoder_layers = []
        encoder_layers.append(nn.Linear(enc_input, enc_hidden_dims[0]))
        encoder_layers.append(activation)
        for l in range(len(enc_hidden_dims) - 1):
            encoder_layers.append(nn.Linear(enc_hidden_dims[l], enc_hidden_dims[l + 1]))
            encoder_layers.append(activation) 
        self.encoder = nn.Sequential(*encoder_layers)
        
        self.estimation = nn.Linear(enc_hidden_dims[-1], sum(num_estimation)) #将编码器的输出映射sum(num_estimation)的状态估计
        self.latent_mu = nn.Linear(enc_hidden_dims[-1], num_latent)
        self.latent_logvar = nn.Linear(enc_hidden_dims[-1], num_latent)
        
        #autoencoder
        autoencoder_layers = []
        autoencoder_layers.append(nn.Linear(autoenc_input, autoenc_hidden_dims[0]))
        autoencoder_layers.append(activation)
        for l in range(len(autoenc_hidden_dims)):
            if l == len(autoenc_hidden_dims) - 1:
                autoencoder_layers.append(nn.Linear(autoenc_hidden_dims[l], autoenc_output))
            else:
                autoencoder_layers.append(nn.Linear(autoenc_hidden_dims[l], autoenc_hidden_dims[l + 1]))
                autoencoder_layers.append(activation)
        self.autoencdoer = nn.Sequential(*autoencoder_layers)
        
        # Optimizer
        self.max_grad_norm = max_grad_norm
        self.learning_rate = learning_rate
        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

        self.num_estimation = num_estimation
        self.ref_value_idx = ref_value_idx
        print(f"State_Estimator: {self.encoder, self.estimation, self.latent_mu, self.latent_logvar, self.autoencdoer}")
    
    def state_estimator(self,obs_history):
        encoded = self.encoder(obs_history)
        estimation = self.estimation(encoded)
        latent_mu = self.latent_mu(encoded)
        latent_logvar = self.latent_logvar(encoded).clip(max=5)
        return estimation, latent_mu, latent_logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Will a single z be enough ti compute the expectation
        for the loss??
        :param mu: (Tensor) Mean of the latent Gaussian
        :param logvar: (Tensor) Standard deviation of the latent Gaussian
        :return:
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu
    
    def sample(self,obs_history,aug_critic_obs_batch,bootstrap,ISbootstrap,with_torch_nograd=True):
        if with_torch_nograd:
            with torch.no_grad():
                estimation, latent_mu, latent_logvar = self.state_estimator(obs_history)
                if ISbootstrap:
                    ground_true_value = torch.ones_like(estimation)
                    for i in range(len(self.num_estimation)):
                        if i==0:
                            est_start_index = 0
                        else:
                            est_start_index = sum(self.num_estimation[:i])
                        est_end_index = sum(self.num_estimation[:i+1])
                        ref_start_index = self.ref_value_idx[i]
                        ref_end_index = self.ref_value_idx[i]+self.num_estimation[i]
                        ground_true_value[:,est_start_index:est_end_index] = aug_critic_obs_batch[:,ref_start_index:ref_end_index]
                    estimation_out = torch.where(bootstrap.unsqueeze(1),
                                                ground_true_value,
                                                estimation)
                else:
                    estimation_out = estimation
                z = self.reparameterize(latent_mu, latent_logvar)
        else:
            estimation, latent_mu, latent_logvar = self.state_estimator(obs_history)
            if ISbootstrap:
                ground_true_value = torch.ones_like(estimation)
                for i in range(len(self.num_estimation)):
                    if i==0:
                        est_start_index = 0
                    else:
                        est_start_index = sum(self.num_estimation[:i])
                    est_end_index = sum(self.num_estimation[:i+1])
                    ref_start_index = self.ref_value_idx[i]
                    ref_end_index = self.ref_value_idx[i]+self.num_estimation[i]
                    ground_true_value[:,est_start_index:est_end_index] = aug_critic_obs_batch[:,ref_start_index:ref_end_index]
                estimation_out = torch.where(bootstrap.unsqueeze(1),
                                            ground_true_value,
                                            estimation)
            else:
                estimation_out = estimation
            z = self.reparameterize(latent_mu, latent_logvar)
        return estimation_out, z, latent_mu, latent_logvar
    
    def forward(self,obs_history):
        estimation, latent_mu, latent_logvar = self.state_estimator(obs_history)
        return estimation, latent_mu

    def update(self, obs_history, next_proprio_obs, aug_critic_obs_batch,
               estimation_loss_coef={},
               est_obs_loss_coef=1.0,
               kl_loss_coef=1.0,
               beta_vae = 1.0,
               lr=None):
        if lr is not None:
            self.learning_rate = lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.learning_rate

        estimation, latent_mu, latent_logvar = self.state_estimator(obs_history)
        estimation_loss_dict = {}
        keys = list(estimation_loss_coef.keys())
        for i in range(len(self.num_estimation)):
            if i==0:
                est_start_index = 0
            else:
                est_start_index = sum(self.num_estimation[:i])
            est_end_index = sum(self.num_estimation[:i+1])
            ref_start_index = self.ref_value_idx[i]
            ref_end_index = self.ref_value_idx[i]+self.num_estimation[i]
            estimation_loss = torch.nn.MSELoss()(estimation[:,est_start_index:est_end_index],
                                            aug_critic_obs_batch[:,ref_start_index:ref_end_index])
            estimation_loss_dict[keys[i]] = estimation_loss
        
        weighted_estimation_loss_buf = [estimation_loss_dict[k]*estimation_loss_coef[k] for k,_ in estimation_loss_dict.items()]
        total_estimation_loss = torch.sum(torch.tensor(weighted_estimation_loss_buf))
            
        latent = self.reparameterize(latent_mu, latent_logvar)
        est_next_proprio_obs = self.autoencdoer(torch.cat((estimation,latent),dim=-1))
        ref_next_proprio_obs = next_proprio_obs.detach()
        # if len(next_proprio_obs.shape) == 55:
        #     wheel_idx = [3,7,11,15]
        #     ref_next_proprio_obs[:,:,wheel_idx] *=0.01
        est_obs_loss = torch.nn.MSELoss()(est_next_proprio_obs,ref_next_proprio_obs)
        kld = -0.5 * torch.sum(1 + latent_logvar - latent_mu.pow(2) - latent_logvar.exp())    
        kl_loss = beta_vae * kld
            
        losses = (total_estimation_loss +
                est_obs_loss_coef * est_obs_loss + 
                kl_loss_coef * kl_loss)

        self.optimizer.zero_grad()
        losses.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return estimation_loss_dict, est_obs_loss, kl_loss