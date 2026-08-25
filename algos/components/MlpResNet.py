import torch.nn as nn
import torch.nn.functional as F
from timm.layers import Mlp
import torch
from torch.utils.checkpoint import checkpoint

class MlpResNetBlock(nn.Module):
    """
    the MLPResnet Blocks used in IDQL: arXiv:2304.10573, Appendix G
    """
    def __init__(self, hidden_dim:int, ac_fn=F.gelu, use_layernorm=False, dropout_rate=0.1):
        super(MlpResNetBlock, self).__init__()
        self.hidden_dim = hidden_dim
        self.use_layernorm = use_layernorm
        self.dropout = nn.Dropout(dropout_rate)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dense1 = nn.Linear(hidden_dim, hidden_dim * 4)
        self.ac_fn = ac_fn
        self.dense2 = nn.Linear(hidden_dim * 4, hidden_dim)
            
    def forward(self, x):
        out = self.dropout(x)
        out = self.norm1(out)
        out = self.dense1(out)
        out = self.ac_fn(out)
        out = self.dense2(out)
        out = x + out
        return out

class MlpResNet(nn.Module):
    """
    the LN_Resnet used in IDQL: arXiv:2304.10573
    """
    def __init__(self, num_blocks:int, input_dim:int, hidden_dim:int, output_size:int, 
                 ac_fn=F.gelu, use_layernorm=True, dropout_rate=0.1):
        super(MlpResNet, self).__init__()
        
        self.dense1 = nn.Linear(input_dim, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, output_size)
        self.ac_fn = ac_fn
        self.mlp_res_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_res_blocks.append(MlpResNetBlock(hidden_dim, ac_fn, use_layernorm, dropout_rate))
            
    def forward(self, x):
        out = self.dense1(x)
        for mlp_res_block in self.mlp_res_blocks:
            out = mlp_res_block(out)
        out = self.ac_fn(out)
        out = self.dense2(out)
        return out

class LearnedPosEmb(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.output_size = output_size
        self.kernel = nn.Parameter(torch.randn(output_size // 2, input_size) * 0.2)

    def forward(self, x):
        f = 2 * torch.pi * x @ self.kernel.T
        f = torch.cat([f.cos(), f.sin()], axis=-1)
        return f

class MPMlpResNet(nn.Module):

    def __init__(self, num_blocks: int, input_dim: int, hidden_dim: int, output_size: int,
                 ac_fn=F.gelu, use_layernorm=True, dropout_rate=0.1,
                 time_dim=32,time_hidden_dim=256):
        super(MPMlpResNet, self).__init__()

        self.dense1 = nn.Linear(input_dim, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, output_size)
        self.ac_fn = ac_fn
        self.mlp_res_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_res_blocks.append(MlpResNetBlock(hidden_dim, ac_fn, use_layernorm, dropout_rate))

        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, time_hidden_dim, norm_layer=nn.LayerNorm)

    def forward(self, sample,timestep,global_cond,r):
        time_embedding = self.time_process(timestep.view(-1, 1))
        timestep_embed = self.time_encoder(time_embedding)

        rs_embedding = self.time_process(r.view(-1, 1))
        rs_embed = self.time_encoder(rs_embedding)

        timestep_embed = timestep_embed + rs_embed

        x = torch.cat([global_cond, timestep_embed, sample], dim=-1)

        out = self.dense1(x)
        for mlp_res_block in self.mlp_res_blocks:
            out = mlp_res_block(out)
        out = self.ac_fn(out)
        out = self.dense2(out)
        return out

class MpScaleMlpResNet(nn.Module):
    def __init__(self, num_blocks: int, input_dim: int, hidden_dim: int, output_size: int,
                 ac_fn=F.gelu, use_layernorm=True, dropout_rate=0.1,
                 time_dim=32, time_hidden_dim=256):
        super(MpScaleMlpResNet, self).__init__()

        self.dense1 = nn.Linear(input_dim, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, output_size)
        self.ac_fn = ac_fn
        self.mlp_res_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_res_blocks.append(MlpResNetBlock(hidden_dim, ac_fn, use_layernorm, dropout_rate))

        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, hidden_dim, norm_layer=nn.LayerNorm)


    def forward(self, sample,timestep,global_cond,r):
        time_embedding = self.time_process(timestep.view(-1, 1))
        timestep_embed = self.time_encoder(time_embedding)

        rs_embedding = self.time_process(r.view(-1, 1))
        rs_embed = self.time_encoder(rs_embedding)

        timestep_embed = timestep_embed + rs_embed

        B, N, D = sample.shape  # [B, N, 32]
        sample = sample.reshape(B * N, D) # [B*N, hidden_dim]
        global_cond = global_cond.reshape(B * N, -1) # [B*N, hidden_dim]
        timestep_embed = timestep_embed.repeat_interleave(N, dim=0)  # [B*N, hidden_dim]

        x = torch.cat([global_cond, timestep_embed, sample], dim=-1)

        out = self.dense1(x)
        for mlp_res_block in self.mlp_res_blocks:
            out = mlp_res_block(out)
        out = self.ac_fn(out)
        out = self.dense2(out)

        out = out.view(B, N, D)
        return out

class DDPMScaleMlpResNet(nn.Module):
    def __init__(self, num_blocks: int, input_dim: int, hidden_dim: int, output_size: int,
                 ac_fn=F.gelu, use_layernorm=True, dropout_rate=0.1,
                 time_dim=32, time_hidden_dim=256):
        super(DDPMScaleMlpResNet, self).__init__()

        self.dense1 = nn.Linear(input_dim, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, output_size)
        self.ac_fn = ac_fn
        self.mlp_res_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_res_blocks.append(MlpResNetBlock(hidden_dim, ac_fn, use_layernorm, dropout_rate))

        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, hidden_dim, norm_layer=nn.LayerNorm)


    def forward(self, sample,timestep,global_cond):
        time_embedding = self.time_process(timestep.view(-1, 1))
        timestep_embed = self.time_encoder(time_embedding)

        # global_cond = self.global_scale(global_cond)

        B, N, D = sample.shape  # [B, N, 32]
        sample = sample.reshape(B * N, D) # [B*N, hidden_dim]
        global_cond = global_cond.reshape(B * N, -1) # [B*N, hidden_dim]
        timestep_embed = timestep_embed.repeat_interleave(N, dim=0)  # [B*N, hidden_dim]

        x = torch.cat([global_cond, timestep_embed, sample], dim=-1)

        out = self.dense1(x)
        for mlp_res_block in self.mlp_res_blocks:
            out = mlp_res_block(out)
        out = self.ac_fn(out)
        out = self.dense2(out)

        out = out.view(B, N, D)
        return out

class MpScaleMlpResNet_WithDis(nn.Module):
    def __init__(self, num_blocks: int, input_dim: int, hidden_dim: int, output_size: int,
                 ac_fn=F.gelu, use_layernorm=True, dropout_rate=0.1,
                 time_dim=32, time_hidden_dim=256
                 ):
        super(MpScaleMlpResNet_WithDis, self).__init__()

        self.dense1 = nn.Linear(input_dim, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, output_size)
        self.ac_fn = ac_fn
        self.mlp_res_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_res_blocks.append(MlpResNetBlock(hidden_dim, ac_fn, use_layernorm, dropout_rate))

        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, hidden_dim, norm_layer=nn.LayerNorm)

        self.num_blocks = num_blocks

    def forward(self, sample, timestep, global_cond, r, is_training=True):
        time_embedding = self.time_process(timestep.view(-1, 1))
        timestep_embed = self.time_encoder(time_embedding)

        rs_embedding = self.time_process(r.view(-1, 1))
        rs_embed = self.time_encoder(rs_embedding)

        timestep_embed = timestep_embed + rs_embed

        B, N, D = sample.shape  # [B, N, 32]
        sample = sample.reshape(B * N, D) # [B*N, hidden_dim]
        global_cond = global_cond.reshape(B * N, -1) # [B*N, hidden_dim]
        timestep_embed = timestep_embed.repeat_interleave(N, dim=0)  # [B*N, hidden_dim]

        x = torch.cat([global_cond, timestep_embed, sample], dim=-1)

        dis_blocks = []
        out = self.dense1(x)
        for idx, mlp_res_block in enumerate(self.mlp_res_blocks):
            out = mlp_res_block(out)
            if idx < self.num_blocks // 2:
                dis_blocks.append(out)

        out = self.ac_fn(out)
        out = self.dense2(out)

        out = out.view(B, N, D)

        if is_training:
            up_features_tensor = torch.stack([f for f in dis_blocks], dim=0)
            return out, up_features_tensor
        else:
            return out





# ---------------------AdaLN-----------------------#
def modulate(x, shift, scale):
    return x * (1 + scale) + shift

class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(
        self,
        channels,
        dropout_rate=0.1,
    ):
        super().__init__()
        self.channels = channels

        self.dropout = nn.Dropout(dropout_rate)
        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels*4, bias=True),
            nn.SiLU(),
            nn.Linear(channels*4, channels, bias=True),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True)
        )

    def forward(self, x, y):

        out = self.dropout(x)
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        out = modulate(self.in_ln(out), shift_mlp, scale_mlp)
        out = self.mlp(out)
        out = x + gate_mlp * out

        return out


class FinalLayer(nn.Module):
    """
    The final layer adopted from DiT.
    """
    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SimpleMLPAdaLN(nn.Module):
    """
    The MLP for Diffusion Loss.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param z_channels: channels in the condition.
    :param num_res_blocks: number of residual blocks per downsample.
    """

    def __init__(
        self,
        num_blocks,
        input_dim,
        cond_dim,
        hidden_dim,
        output_size,
        time_dim=32,
        time_hidden_dim=256,
        grad_checkpointing=False,
        dropout_rate=0.1,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_size = output_size
        self.num_blocks = num_blocks
        self.grad_checkpointing = grad_checkpointing

        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, hidden_dim, norm_layer=nn.LayerNorm)

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)

        res_blocks = []
        for i in range(num_blocks):
            res_blocks.append(ResBlock(
                hidden_dim,
                dropout_rate,
            ))

        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayer(hidden_dim, output_size)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP


        # Zero-out adaLN modulation layers
        for block in self.res_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, sample,timestep,global_cond,r):
        """
        Apply the model to an input batch.
        :param x: an [N x C] Tensor of inputs.
        :param t: a 1-D batch of timesteps.
        :param c: conditioning from AR transformer.
        :return: an [N x C] Tensor of outputs.
        """
        time_embedding = self.time_process(timestep.view(-1, 1))
        timestep_embed = self.time_encoder(time_embedding)

        rs_embedding = self.time_process(r.view(-1, 1))
        rs_embed = self.time_encoder(rs_embedding)

        timestep_embed = timestep_embed + rs_embed

        B, N, D = sample.shape  # [B, N, 32]
        sample = sample.reshape(B * N, D)  # [B*N, 32]
        global_cond = global_cond.reshape(B * N, -1)  # [B*N, hidden_dim]
        timestep_embed = timestep_embed.repeat_interleave(N, dim=0)  # [B*N, hidden_dim]

        x = self.input_proj(sample)
        y = torch.cat([global_cond, timestep_embed], dim=-1)
        y = self.cond_proj(y)

        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.res_blocks:
                x = checkpoint(block, x, y)
        else:
            for block in self.res_blocks:
                x = block(x, y)

        out = self.final_layer(x, y)
        out = out.view(B, N, D)

        return out

class MpScaleMlpResNet_AdaLN(nn.Module):
    def __init__(self, num_blocks: int, input_dim: int, hidden_dim: int, output_size: int,
                 ac_fn=F.gelu, use_layernorm=True, dropout_rate=0.1,
                 time_dim=32, time_hidden_dim=256):
        super(MpScaleMlpResNet_AdaLN, self).__init__()

        self.dense1 = nn.Linear(input_dim, hidden_dim)
        self.dense2 = nn.Linear(hidden_dim, output_size)
        self.ac_fn = ac_fn
        self.mlp_res_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_res_blocks.append(MlpResNetBlock(hidden_dim, ac_fn, use_layernorm, dropout_rate))

        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, hidden_dim, norm_layer=nn.LayerNorm)


    def forward(self, sample,timestep,global_cond,r):
        time_embedding = self.time_process(timestep.view(-1, 1))
        timestep_embed = self.time_encoder(time_embedding)

        rs_embedding = self.time_process(r.view(-1, 1))
        rs_embed = self.time_encoder(rs_embedding)

        timestep_embed = timestep_embed + rs_embed

        B, N, D = sample.shape  # [B, N, 32]
        sample = sample.reshape(B * N, D) # [B*N, hidden_dim]
        global_cond = global_cond.reshape(B * N, -1) # [B*N, hidden_dim]
        timestep_embed = timestep_embed.repeat_interleave(N, dim=0)  # [B*N, hidden_dim]

        x = torch.cat([global_cond, timestep_embed, sample], dim=-1)

        out = self.dense1(x)
        for mlp_res_block in self.mlp_res_blocks:
            out = mlp_res_block(out)
        out = self.ac_fn(out)
        out = self.dense2(out)

        out = out.view(B, N, D)
        return out