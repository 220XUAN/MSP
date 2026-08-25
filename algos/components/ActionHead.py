import time
from timm.layers import Mlp
import math
import torch
import torch.nn as nn
from einops import rearrange
import numpy as np
from functools import partial

from .MlpResNet import MlpResNet, MPMlpResNet, MpScaleMlpResNet, MpScaleMlpResNet_WithDis, DDPMScaleMlpResNet

class LearnedPosEmb(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.output_size = output_size
        self.kernel = nn.Parameter(torch.randn(output_size // 2, input_size) * 0.2)
            
    def forward(self, x):
        f = 2 * torch.pi * x @ self.kernel.T
        f = torch.cat([f.cos(), f.sin()], axis=-1)
        return f


def sum_flat(x):
    """
    Take the mean over all non-batch dimensions.
    """
    return torch.sum(x, dim=list(range(1, len(x.size()))))


def stopgrad(x):
    return x.detach()


def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """
    Adaptive L2 loss: sg(w) * ||?||_2^2, where w = 1 / (||?||^2 + c)^p, p = 1 - ?
    Args:
        error: Tensor of shape (B, C, W, H)
        gamma: Power used in original ||?||^{2?} loss
        c: Small constant for stability
    Returns:
        Scalar loss
    """
    delta_sq = torch.mean(error ** 2, dim=tuple(range(1, error.ndim)))
    # delta_sq = torch.sum(error ** 2, dim=tuple(range(1, error.ndim)))
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    loss = delta_sq
    return (stopgrad(w) * loss).mean()

def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


def extract(a, x_shape):
    '''
    align the dimention of alphas_cumprod_t to x_shape
    
    a: alphas_cumprod_t, B
    x_shape: B x F x F x F
    output: alphas_cumprod_t B x 1 x 1 x 1]
    '''
    b, *_ = a.shape
    return a.reshape(b, *((1,) * (len(x_shape) - 1)))

class DDPMHead(nn.Module):
    def __init__(
        self, 
        action_size: int = 7,
        num_blocks:int = 3, 
        input_dim:int = 544, 
        hidden_dim: int = 256,
        time_dim: int = 32,
        num_timesteps: int = 25,
        time_hidden_dim: int=256
    ):
        super().__init__()
        self.time_dim = time_dim
        self.num_timesteps = num_timesteps
        self.time_hidden_dim = time_hidden_dim
        self.action_size = action_size
        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, time_hidden_dim, norm_layer=nn.LayerNorm)
        self.model = MlpResNet(num_blocks=num_blocks, 
                               input_dim=input_dim + action_size + time_hidden_dim,
                               hidden_dim=hidden_dim, output_size=action_size)
        self.init_ddpm()

    def init_ddpm(self, device='cuda'):
        self.betas = cosine_beta_schedule(self.num_timesteps).to(device)
        self.alphas = (1 - self.betas).to(device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(device)
    
    def forward_features(self, all_obs, t_tensor, noise_action):
        time_embedding = self.time_process(t_tensor.view(-1, 1))
        time_embedding = self.time_encoder(time_embedding)
        input_feature = torch.cat([all_obs, time_embedding, noise_action], dim=-1)
        noise_pred = self.model(input_feature)
        return noise_pred

    def forward(self, all_obs, cur_action):
        noise, t_tensor, noise_action = self.add_noise(cur_action)
        noise_pred = self.forward_features(all_obs, t_tensor, noise_action)
        return noise, t_tensor, noise_action, noise_pred
    
    def generate(self, all_obs):
        t0 = time.time()
        shape = (all_obs.shape[0], self.action_size)
        action = torch.randn(shape, device=all_obs.device)
        for t in reversed(range(self.num_timesteps)):
            t_tensor = torch.full((shape[0], 1), t, device=all_obs.device)
            noise_pred = self.forward_features(all_obs, t_tensor, action)
            action = self.denoise(action, t_tensor, noise_pred)
        t1 = time.time()
        # print(f'test time:{(t1-t0):.6f}')
        return action

    def add_noise(self, x0: torch.Tensor):
        B = x0.shape[0]
        noise = torch.randn_like(x0, device=x0.device)
        t = torch.randint(0, self.num_timesteps, (B, ), device=x0.device)
        xt = self.q_sample(x0, t, noise)
        return noise, t, xt
    
    def denoise(self, x, t_tensor, noise):
        x = self.p_sample(x, t_tensor, noise)
        return x

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        """
        sample noisy xt from x0, q(xt|x0), forward process
        
        Input:
        x0: ground truth value, here x0 is typically the ground truth action
        t: timestep
        noise: noise
        
        Return: noisy samples
        """
        alphas_cumprod_t = self.alphas_cumprod[t]
        xt = x0 * extract(torch.sqrt(alphas_cumprod_t), x0.shape) + noise * extract(torch.sqrt(1 - alphas_cumprod_t), x0.shape)
        return xt
       
    def p_sample(self, xt: torch.Tensor, t: torch.Tensor, noise_pred: torch.Tensor, guidance_strength=0, clip_sample=True, ddpm_temperature=1.):
        """
        sample xt-1 from xt, p(xt-1|xt)
        
        Input:
        xt: noisy samples, here xt is typically the noisy ground truth action
        t: timestep
        noise_pred: predicted noise
        guidance_strength: the strength of the guidance
        clip_sample: whether to clip the sample to [-1, 1]
        ddpm_temperature: the temperature of the noise
        
        Return: sample xt-1
        """
        alpha1 = 1 / torch.sqrt(self.alphas[t])
        alpha2 = (1 - self.alphas[t]) / (torch.sqrt(1 - self.alphas_cumprod[t]))
        
        xtm1 = alpha1 * (xt - alpha2 * noise_pred)
        
        noise = torch.randn_like(xtm1, device=xt.device) * ddpm_temperature
        xtm1 = xtm1 + (t > 0) * (torch.sqrt(self.betas[t]) * noise)
        
        if clip_sample:
            xtm1 = torch.clip(xtm1, -1., 1.)
        return xtm1


class MPFlowhead(nn.Module):
    def __init__(
            self,
            action_size: int = 6*7, # 6*7
            num_blocks: int = 3,
            input_dim: int = 544,
            hidden_dim: int = 256,
            time_dim: int = 32,
            num_timesteps: int = 25,
            time_hidden_dim: int = 256
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.time_hidden_dim = time_hidden_dim
        self.action_size = action_size

        self.model = MPMlpResNet(num_blocks=num_blocks,
                               input_dim=input_dim + action_size + time_hidden_dim,
                               hidden_dim=hidden_dim, output_size=action_size,
                               time_dim=time_dim,time_hidden_dim=time_hidden_dim)

        self.device='cuda'

        self.flow_ratio = 0.50
        self.time_dist = ['lognorm', -0.4, 1.0]
        self.cfg_ratio = 0.10
        cfg_scale = 2.0
        # experimental
        self.cfg_uncond = 'u'
        self.w = cfg_scale

    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.rand(batch_size, 2).astype(np.float32)
        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid

        # Assign t = max, r = min, for each pair
        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        return t, r

    def forward(self, condition, cur_action):
        batch_size, _ = cur_action.shape

        x = cur_action
        t, r = self.sample_t_r(batch_size, self.device)
        t_ = rearrange(t, "b -> b 1")
        r_ = rearrange(r, "b -> b 1")
        e = torch.randn_like(x)
        # x = normalize_to_neg1_1(x)
        z = (1 - t_) * x + t_ * e
        v = e - x

        if self.w is not None:
            with torch.no_grad():
                u_t = self.model(
                            sample=z,
                            timestep=t,
                            global_cond=condition,
                            r=t)
            v_hat = self.w * v + (1 - self.w) * u_t
        else:
            v_hat = v

        model_partial = partial(self.model, global_cond=condition)
        u, dudt = torch.autograd.functional.jvp(
            lambda z, t, r: model_partial(sample=z, timestep=t, r=r),
            # model,
            (z, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r)),
            create_graph=True
        )

        u_tgt = v_hat - (t_ - r_) * dudt

        error = u - stopgrad(u_tgt)
        loss = adaptive_l2_loss(error)

        mse_val = (stopgrad(error) ** 2).mean()

        loss_dict = {
            'bc_loss': loss.item(),
            'mse_val': mse_val.item()
        }

        return loss, loss_dict

    def generate(self, all_obs):
        t0 = time.time()
        sample = torch.randn([all_obs.shape[0], self.action_size]).cuda()
        t = torch.ones((all_obs.shape[0],), device=all_obs.device)
        r = torch.zeros((all_obs.shape[0],), device=all_obs.device)

        sample = sample - self.model(sample=sample,
                                     timestep=t,
                                     global_cond=all_obs,
                                     r=r,
                                     )
        t1 = time.time()
        # print(f'test time:{(t1 - t0):.6f}')
        return sample

class MPScalseFlowhead(nn.Module):
    def __init__(
            self,
            action_size: int = 16, # latent_action_dim
            num_blocks: int = 3,
            input_dim: int = 256,
            hidden_dim: int = 256,
            time_dim: int = 32,
            time_hidden_dim: int = 256
    ):
        super().__init__()
        self.time_hidden_dim = time_hidden_dim
        self.action_size = action_size

        self.model = MpScaleMlpResNet(num_blocks=num_blocks,
                               input_dim=input_dim + action_size + time_hidden_dim,
                               hidden_dim=hidden_dim, output_size=action_size,
                               time_dim=time_dim,time_hidden_dim=time_hidden_dim)
        # self.model = SimpleMLPAdaLN(num_blocks=num_blocks,
        #                               input_dim=action_size,
        #                               cond_dim =input_dim + time_hidden_dim,
        #                               hidden_dim=hidden_dim, output_size=action_size,
        #                               time_dim=time_dim, time_hidden_dim=time_hidden_dim)

        self.device='cuda'

        self.flow_ratio = 0.50
        self.time_dist = ['lognorm', -0.4, 1.0]
        self.cfg_ratio = 0.10
        cfg_scale = 2.0
        # experimental
        self.cfg_uncond = 'u'
        self.w = cfg_scale

    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.rand(batch_size, 2).astype(np.float32)
        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid

        # Assign t = max, r = min, for each pair
        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        return t, r

    def forward(self, cur_action, condition):
        batch_size, _, _ = cur_action.shape

        x = cur_action
        t, r = self.sample_t_r(batch_size, self.device)
        t_ = rearrange(t, "b -> b 1 1")
        r_ = rearrange(r, "b -> b 1 1")
        e = torch.randn_like(x)
        # x = normalize_to_neg1_1(x)
        z = (1 - t_) * x + t_ * e
        v = e - x

        if self.w is not None:
            with torch.no_grad():
                u_t = self.model(
                            sample=z,
                            timestep=t,
                            global_cond=condition,
                            r=t)
            v_hat = self.w * v + (1 - self.w) * u_t
        else:
            v_hat = v

        model_partial = partial(self.model, global_cond=condition)
        u, dudt = torch.autograd.functional.jvp(
            lambda z, t, r: model_partial(sample=z, timestep=t, r=r),
            # model,
            (z, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r)),
            create_graph=True
        )

        u_tgt = v_hat - (t_ - r_) * dudt

        error = u - stopgrad(u_tgt)
        loss = adaptive_l2_loss(error)

        mse_val = (stopgrad(error) ** 2).mean()

        loss_dict = {
            'bc_loss': loss.item(),
            'mse_val': mse_val.item()
        }

        return loss, loss_dict

    def generate(self, cond_data, sample):
        t0 = time.time()
        t = torch.ones((cond_data.shape[0],), device=cond_data.device)
        r = torch.zeros((cond_data.shape[0],), device=cond_data.device)

        sample = sample - self.model(sample=sample,
                                     timestep=t,
                                     global_cond=cond_data,
                                     r=r,
                                     )
        t1 = time.time()
        # print(f'test time:{(t1 - t0):.6f}')
        return sample

class MPScalseDDPMhead(nn.Module):
    def __init__(
        self,
        action_size: int = 7,
        num_blocks: int = 3,
        input_dim: int = 544,
        hidden_dim: int = 256,
        time_dim: int = 32,
        num_timesteps: int = 25,
        time_hidden_dim: int = 256
    ):
        super().__init__()
        self.time_dim = time_dim
        self.num_timesteps = num_timesteps
        self.time_hidden_dim = time_hidden_dim
        self.action_size = action_size
        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, time_hidden_dim, norm_layer=nn.LayerNorm)

        self.model = DDPMScaleMlpResNet(num_blocks=num_blocks,
                                      input_dim=input_dim + action_size + time_hidden_dim,
                                      hidden_dim=hidden_dim, output_size=action_size,
                                      time_dim=time_dim, time_hidden_dim=time_hidden_dim)
        self.init_ddpm()

    def init_ddpm(self, device='cuda'):
        self.betas = cosine_beta_schedule(self.num_timesteps).to(device)
        self.alphas = (1 - self.betas).to(device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(device)

    def forward_features(self, all_obs, t_tensor, noise_action):

        noise_pred = self.model(
                            sample=noise_action,
                            timestep=t_tensor,
                            global_cond=all_obs)
        return noise_pred

    def forward(self, cur_action, condition):
        noise, t_tensor, noise_action = self.add_noise(cur_action)
        noise_pred = self.forward_features(condition, t_tensor, noise_action)

        loss = (((noise_pred - noise) ** 2).sum(axis = -1)).mean()

        loss_dict = {
            'bc_loss': loss.item(),
        }

        return loss, loss_dict

    def generate(self, all_obs):
        t0 = time.time()
        shape = (all_obs.shape[0], self.action_size)
        action = torch.randn(shape, device=all_obs.device)
        for t in reversed(range(self.num_timesteps)):
            t_tensor = torch.full((shape[0], 1), t, device=all_obs.device)
            noise_pred = self.forward_features(all_obs, t_tensor, action)
            action = self.denoise(action, t_tensor, noise_pred)
        t1 = time.time()
        # print(f'test time:{(t1-t0):.6f}')
        return action

    def add_noise(self, x0: torch.Tensor):
        B = x0.shape[0]
        noise = torch.randn_like(x0, device=x0.device)
        t = torch.randint(0, self.num_timesteps, (B,), device=x0.device)
        xt = self.q_sample(x0, t, noise)
        return noise, t, xt

    def denoise(self, x, t_tensor, noise):
        x = self.p_sample(x, t_tensor, noise)
        return x

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        """
        sample noisy xt from x0, q(xt|x0), forward process

        Input:
        x0: ground truth value, here x0 is typically the ground truth action
        t: timestep
        noise: noise

        Return: noisy samples
        """
        alphas_cumprod_t = self.alphas_cumprod[t]
        xt = x0 * extract(torch.sqrt(alphas_cumprod_t), x0.shape) + noise * extract(torch.sqrt(1 - alphas_cumprod_t),
                                                                                    x0.shape)
        return xt

    def p_sample(self, xt: torch.Tensor, t: torch.Tensor, noise_pred: torch.Tensor, guidance_strength=0,
                 clip_sample=True, ddpm_temperature=1.):
        """
        sample xt-1 from xt, p(xt-1|xt)

        Input:
        xt: noisy samples, here xt is typically the noisy ground truth action
        t: timestep
        noise_pred: predicted noise
        guidance_strength: the strength of the guidance
        clip_sample: whether to clip the sample to [-1, 1]
        ddpm_temperature: the temperature of the noise

        Return: sample xt-1
        """
        alpha1 = 1 / torch.sqrt(self.alphas[t])
        alpha2 = (1 - self.alphas[t]) / (torch.sqrt(1 - self.alphas_cumprod[t]))

        xtm1 = alpha1 * (xt - alpha2 * noise_pred)

        noise = torch.randn_like(xtm1, device=xt.device) * ddpm_temperature
        xtm1 = xtm1 + (t > 0) * (torch.sqrt(self.betas[t]) * noise)

        if clip_sample:
            xtm1 = torch.clip(xtm1, -1., 1.)
        return xtm1

class MPScalseFlowhead_WithDis(nn.Module):
    def __init__(
            self,
            action_size: int = 16, # latent_action_dim
            num_blocks: int = 3,
            input_dim: int = 256,
            hidden_dim: int = 256,
            time_dim: int = 32,
            time_hidden_dim: int = 256,
            dis_loss_scale = 0.01,
    ):
        super().__init__()
        self.time_hidden_dim = time_hidden_dim
        self.action_size = action_size
        self.dis_loss_scale = dis_loss_scale

        self.model = MpScaleMlpResNet_WithDis(num_blocks=num_blocks,
                               input_dim=input_dim + action_size + time_hidden_dim,
                               hidden_dim=hidden_dim, output_size=action_size,
                               time_dim=time_dim,time_hidden_dim=time_hidden_dim)

        self.device='cuda'

        self.flow_ratio = 0.50
        self.time_dist = ['lognorm', -0.4, 1.0]
        self.cfg_ratio = 0.10
        cfg_scale = 2.0
        # experimental
        self.cfg_uncond = 'u'
        self.w = cfg_scale

    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.rand(batch_size, 2).astype(np.float32)
        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid

        # Assign t = max, r = min, for each pair
        t_np = np.maximum(samples[:, 0], samples[:, 1])
        r_np = np.minimum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        return t, r

    def forward(self, cur_action, condition):
        batch_size, _, _ = cur_action.shape

        x = cur_action
        t, r = self.sample_t_r(batch_size, self.device)
        t_ = rearrange(t, "b -> b 1 1")
        r_ = rearrange(r, "b -> b 1 1")
        e = torch.randn_like(x)
        # x = normalize_to_neg1_1(x)
        z = (1 - t_) * x + t_ * e
        v = e - x

        if self.w is not None:
            with torch.no_grad():
                u_t, _ = self.model(
                            sample=z,
                            timestep=t,
                            global_cond=condition,
                            r=t)
            v_hat = self.w * v + (1 - self.w) * u_t
        else:
            v_hat = v

        model_partial = partial(self.model, global_cond=condition)
        pred, dudt = torch.autograd.functional.jvp(
            lambda z, t, r: model_partial(sample=z, timestep=t, r=r),
            # model,
            (z, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r)),
            create_graph=True
        )

        u_tgt = v_hat - (t_ - r_) * dudt[0]

        error = pred[0] - stopgrad(u_tgt)
        meanflow_loss = adaptive_l2_loss(error)

        dis_loss = 0
        for i in range(pred[1].shape[0]):
            dis_loss += self.dispersive_loss(pred[1][i])

        loss = meanflow_loss + self.dis_loss_scale * dis_loss

        mse_val = (stopgrad(error) ** 2).mean()

        loss_dict = {
            'bc_loss': loss.item(),
            'mse_val': mse_val.item(),
            'meanflow_loss': meanflow_loss.item(),
            'dis_loss': dis_loss.item()
        }

        return loss, loss_dict

    def dispersive_loss(self, z, tau=1.0):

        dist_matrix = torch.cdist(z, z, p=2) ** 2
        # ??????0????1
        # mean = torch.mean(dist_matrix)
        # std = torch.std(dist_matrix) + 1e-8  # ????
        # dist_matrix = (dist_matrix - mean) / std
        dist_matrix = dist_matrix / (torch.max(dist_matrix))
        exp_term = torch.exp(-dist_matrix / tau)
        mean_exp = torch.mean(exp_term)
        loss = torch.log(mean_exp)  #

        return loss

    def generate(self, cond_data, sample):
        t0 = time.time()
        t = torch.ones((cond_data.shape[0],), device=cond_data.device)
        r = torch.zeros((cond_data.shape[0],), device=cond_data.device)

        sample = sample - self.model(sample=sample,
                                     timestep=t,
                                     global_cond=cond_data,
                                     r=r,
                                     is_training=False,
                                     )
        t1 = time.time()
        # print(f'test time:{(t1 - t0):.6f}')
        return sample



class BaseHead(nn.Module):
    def __init__(
        self, 
        action_size: int = 7,
        num_blocks:int = 3, 
        input_dim:int = 544, 
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.action_size = action_size
        self.model = MlpResNet(num_blocks=num_blocks, input_dim=input_dim,
                               hidden_dim=hidden_dim, output_size=action_size)
    
    def forward(self, all_obs):
        action = self.model(all_obs)
        return action
    
    def generate(self, all_obs):
        action = self.model(all_obs)
        return action