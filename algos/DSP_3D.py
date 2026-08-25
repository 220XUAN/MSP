import os
import torch
import torch.nn as nn
from torch.nn import functional as F

from algos.components.ResNet import FilmResNet
from algos.MidPlanner import DnceLatentProj

from transformers import BertConfig,BertModel
from einops import reduce
import utils.utils as utils

class DSP(nn.Module):
    def __init__(
        self,
        action_dim=7,
        action_chunk=16,
        obs_feature_dim=512,
        all_obs_dim=1033,

    ):
        super().__init__()

        self.action_dim = action_dim
        self.action_chunk = action_chunk

        self.image_encoder = DnceLatentProj()
        self.vision_encoder = FilmResNet(image_dim=3, cond_dim=1024, backbone_name="resnet34")

        self.upsample = nn.Upsample(scale_factor=2, mode='linear')
        config = BertConfig(hidden_size=obs_feature_dim, num_attention_heads=8, intermediate_size=obs_feature_dim * 4,
                            num_hidden_layers=4)
        self.cross_attention = BertModel(config)
        self.action_projection = nn.Linear(obs_feature_dim, action_dim)
        self.condition_projection = nn.Linear(all_obs_dim, obs_feature_dim)

    def compute_loss(self, data):
        actions = self.get_raw_action(data)

        condition = self.get_obs(data) # [b,1024+9]
        condition = condition.unsqueeze(1) # [b,1,1024+9]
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


    def generate(self, **data):
        self.eval()

        with torch.no_grad():
            cur_images = data["cur_images"]
            instruction = data["instruction"]
            cur_proprios = data["cur_proprios"]

            conditions = self.image_encoder.lang_proj(instruction)  # [B,1024]

            B, V, C, H, W = cur_images.shape
            cond = conditions.unsqueeze(1).repeat(1, V, 1).reshape(B * V, -1)  # B*V 1024
            vision_obs = cur_images.reshape(B * V, C, H, W)  # B*2 3 224 224
            vision_semantics = self.vision_encoder(vision_obs, cond)  # [B*V 512]
            vision_semantics = vision_semantics.reshape(B, -1)  # [B,1024]
            condition = torch.cat([vision_semantics, cur_proprios], dim=-1)  # 1024,9
            condition = condition.unsqueeze(1)  # [b,1,1024+9]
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

            action = action_pred.reshape(B,-1)

            details = dict(actions=action)

        action, details = utils.process_outputs(action, **details)
        # Note: 'actions' must be in the dict
        return action, details

    def get_raw_action(self, data):
        action = data["cur_actions"]
        B, _ = action.shape
        action = action.reshape(B, self.action_chunk, self.action_dim)

        return action

    def get_obs(self, data):
        cur_images = data["cur_images"]
        instruction = data["instruction"]
        cur_proprios = data["cur_proprios"]

        conditions = self.image_encoder.lang_proj(instruction)  # [B,1024]

        B, V, C, H, W = cur_images.shape
        cond = conditions.unsqueeze(1).repeat(1, V, 1).reshape(B * V, -1)  # B*V 1024
        vision_obs = cur_images.reshape(B * V, C, H, W)  # B*2 3 224 224
        vision_semantics = self.vision_encoder(vision_obs, cond)  # [B*V 512]
        vision_semantics = vision_semantics.reshape(B, -1)  # [B,1024]
        all_obs = torch.cat([vision_semantics, cur_proprios], dim=-1)  # 1024,9

        return all_obs

import os
import torch
import time
from sympy.integrals.heurisch import components
import torch.nn as nn

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.pytorch_util import dict_apply

from termcolor import cprint

class DSP3D(BaseImagePolicy):
    def __init__(
            self,
            image_encoder,
            action_dim,
            action_chunk,
            n_action_steps,
            n_obs_steps,
            obs_feature_dim, # 512
            **kwargs
    ):
        super().__init__(**kwargs)

        self.action_dim = action_dim
        self.action_chunk = action_chunk
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps

        self.image_encoder = image_encoder

        self.normalizer = LinearNormalizer()

        self.use_pc_color = image_encoder.use_pc_color
        self.pointnet_type = image_encoder.pointnet_type
        cprint(
            f"[DiffusionUnetHybridPointcloudPolicy] use_pc_color: {self.use_pc_color}",
            "yellow",
        )
        cprint(
            f"[DiffusionUnetHybridPointcloudPolicy] pointnet_type: {self.pointnet_type}",
            "yellow",
        )

        all_obs_dim = image_encoder.output_shape() * n_obs_steps

        self.upsample = nn.Upsample(scale_factor=2, mode='linear')
        config = BertConfig(hidden_size=obs_feature_dim, num_attention_heads=8, intermediate_size=obs_feature_dim * 4,
                            num_hidden_layers=4)
        self.cross_attention = BertModel(config)
        self.action_projection = nn.Linear(obs_feature_dim, action_dim)
        self.condition_projection = nn.Linear(all_obs_dim, obs_feature_dim)

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, data):
        actions = self.get_raw_action(data)

        condition = self.get_obs(data)
        condition = condition.unsqueeze(1)
        condition = self.condition_projection(condition)

        action_pred = torch.zeros(condition.size(0), 1, condition.size(2), device=condition.device)

        while action_pred.shape[1] < actions.shape[1]:  # T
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

    def get_raw_action(self, batch):
        action = self.normalizer["action"].normalize(batch["action"])

        return action

    def get_obs(self, data):
        nobs = self.normalizer.normalize(data["obs"])
        nactions = self.normalizer['action'].normalize(data['action'])
        batch_size = nactions.shape[0]

        if not self.use_pc_color:
            nobs["point_cloud"] = nobs["point_cloud"][..., :3]

        this_nobs = dict_apply(nobs,
                               lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.image_encoder(this_nobs)
        # reshape back to B, Do
        global_cond = nobs_features.reshape(batch_size, -1)

        return global_cond

    def predict_action(self, obs_dict):
        nobs = self.normalizer.normalize(obs_dict)
        if not self.use_pc_color:
            nobs["point_cloud"] = nobs["point_cloud"][..., :3]

        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        Da = self.action_dim
        To = self.n_obs_steps

        this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.image_encoder(this_nobs)
        # reshape back to B, Do
        global_cond = nobs_features.reshape(B, -1)

        condition = global_cond.unsqueeze(1)  # [b,1,1024]
        condition = self.condition_projection(condition)

        action_pred = torch.zeros(condition.size(0), 1, condition.size(2), device=condition.device)

        while action_pred.shape[1] < self.action_chunk:
            action_pred = self.upsample(action_pred.transpose(1, 2)).transpose(1, 2)
            input_action = torch.cat([action_pred, condition], dim=1)

            attention_output = self.cross_attention(inputs_embeds=input_action).last_hidden_state
            action_pred = attention_output[:, :action_pred.shape[1], :]

        action_pred = action_pred[:, :self.action_chunk, :]
        action_pred = self.action_projection(action_pred)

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
