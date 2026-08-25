import os
import torch
import torch.nn as nn
from torch.nn import functional as F


from transformers import BertConfig,BertModel
from einops import reduce
import utils.utils as utils

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.pytorch_util import dict_apply

class DSP_DP(BaseImagePolicy):
    def __init__(
        self,
        image_encoder,
        action_dim=7,
        action_chunk=20,
        n_obs_steps=2,
        obs_feature_dim=512,
        all_obs_dim=3086,
    ):
        super().__init__()

        self.action_dim = action_dim
        self.action_chunk = action_chunk
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = 8
        self.image_encoder = image_encoder

        self.upsample = nn.Upsample(scale_factor=2, mode='linear')
        config = BertConfig(hidden_size=obs_feature_dim, num_attention_heads=8, intermediate_size=obs_feature_dim * 4,
                            num_hidden_layers=4)
        self.cross_attention = BertModel(config)
        self.action_projection = nn.Linear(obs_feature_dim, action_dim)
        self.condition_projection = nn.Linear(all_obs_dim, obs_feature_dim)

        self.normalizer = LinearNormalizer()

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, data):
        actions = self.get_raw_action(data)

        condition = self.get_obs(data) # [b,Do]
        condition = condition.unsqueeze(1) # [b,1,Do]
        condition = self.condition_projection(condition)

        action_pred = torch.zeros(condition.size(0), 1, condition.size(2), device=condition.device)

        while action_pred.shape[1] < actions.shape[1]: # T
            action_pred = self.upsample(action_pred.transpose(1, 2)).transpose(1, 2)
            input_action = torch.cat([action_pred, condition], dim=1)

            attention_output = self.cross_attention(inputs_embeds=input_action).last_hidden_state
            action_pred = attention_output[:, :action_pred.shape[1], :]

        action_pred = action_pred[:, :actions.shape[1], :]
        action_pred = self.action_projection(action_pred)

        loss = F.mse_loss(action_pred, actions, reduction='none')
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        loss = loss.mean()

        info = {
            'loss': loss.item(),
        }

        return loss, info


    def predict_action(self, obs_dict):

        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        Da = self.action_dim
        To = self.n_obs_steps

        this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.image_encoder(this_nobs)
        # reshape back to B, Do
        global_cond = nobs_features.reshape(B, -1)

        condition = global_cond.unsqueeze(1)  # [b,1,Do]
        condition = self.condition_projection(condition)

        action_pred = torch.zeros(condition.size(0), 1, condition.size(2), device=condition.device)

        while action_pred.shape[1] < self.action_chunk:
            action_pred = self.upsample(action_pred.transpose(1, 2)).transpose(1, 2)
            input_action = torch.cat([action_pred, condition], dim=1)

            attention_output = self.cross_attention(inputs_embeds=input_action).last_hidden_state
            action_pred = attention_output[:, :action_pred.shape[1], :]

        action_pred = action_pred[:, :self.action_chunk, :]
        action_pred = self.action_projection(action_pred)

        # action_pred = action_pred[:, :self.num_action, :]

        naction_pred = action_pred[..., :Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]

        result = {
            'action': action,
            'action_pred': action_pred
        }
        return result

    def get_raw_action(self, batch):
        action = self.normalizer["action"].normalize(batch["action"])

        return action

    def get_obs(self, data):
        nobs = self.normalizer.normalize(data["obs"])
        nactions = self.normalizer['action'].normalize(data['action'])
        batch_size = nactions.shape[0]

        this_nobs = dict_apply(nobs,
                               lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.image_encoder(this_nobs)
        # reshape back to B, Do
        global_cond = nobs_features.reshape(batch_size, -1)

        return global_cond

