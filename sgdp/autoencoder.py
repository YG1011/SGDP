import torch
from torch.nn import Module

from .dgcnn import DGCNNEncoder
from .pointnet import PointNetEncoder
from .diffusion import DiffusionPoint, PointwiseNet, VarianceSchedule


class AutoEncoder(Module):

    def __init__(self, args):
        super().__init__()
        self.args = args
        encoder_type = getattr(args, 'encoder_type', 'pointnet').lower()
        if encoder_type == 'dgcnn':
            self.encoder = DGCNNEncoder(
                zdim=args.latent_dim,
                k=getattr(args, 'dgcnn_k', 20),
                emb_dims=getattr(args, 'dgcnn_emb_dims', 1024)
            )
        else:
            self.encoder = PointNetEncoder(zdim=args.latent_dim)
        self.diffusion = DiffusionPoint(
            net = PointwiseNet(point_dim=3, context_dim=args.latent_dim, residual=args.residual),
            var_sched = VarianceSchedule(
                num_steps=args.num_steps,
                beta_1=args.beta_1,
                beta_T=args.beta_T,
                mode=args.sched_mode
            )
        )

    def encode(self, x):
        """
        Args:
            x:  Point clouds to be encoded, (B, N, d).
        """
        code, _ = self.encoder(x)
        return code

    def decode(self, code, num_points, flexibility=0.0, ret_traj=False):
        return self.diffusion.sample(num_points, code, flexibility=flexibility, ret_traj=ret_traj)

    def get_loss(self, x):
        code = self.encode(x)
        loss = self.diffusion.get_loss(x, code)
        return loss
    
    def forward(self, x, flexibility=0.0, ret_traj=False):

        code = self.encode(x)  # [B, latent_dim]
        rec = self.decode(code, num_points=x.shape[1],
                          flexibility=flexibility,
                          ret_traj=ret_traj)
        return rec
