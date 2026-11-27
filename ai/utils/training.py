from math import inf
from typing import Literal, Dict, Any, Optional
import os

import torch
import torch.nn.functional as F

def minmax_normalize(matrix: torch.Tensor, eps=1e-6) -> torch.Tensor:
  d_min = matrix.amin(dim=(-2, -1), keepdim=True)
  d_max = matrix.amax(dim=(-2, -1), keepdim=True)
  
  return (matrix - d_min) / (d_max - d_min + eps)

class SSILoss(torch.nn.Module):
  def forward(self, pred, target):
    B = pred.shape[0]
    pred_flat = pred.float().reshape(B, -1)
    target_flat = target.float().reshape(B, -1)
    
    w = (torch.isfinite(target_flat) & (target_flat > 0)).float()
    target_flat = torch.nan_to_num(target_flat) * w
    n = w.sum(1, keepdim=True).clamp(min=1)

    t_mean = (target_flat * w).sum(1, keepdim=True) / n
    t_std = (((target_flat - t_mean) ** 2 * w).sum(1, keepdim=True) / n).sqrt().clamp(min=1e-3)
    target_flat = (target_flat - t_mean) / t_std

    pred_mean = (pred_flat * w).sum(1, keepdim=True) / n
    target_mean = (target_flat * w).sum(1, keepdim=True) / n
    pred_var = (((pred_flat - pred_mean) ** 2) * w).sum(1, keepdim=True) / n
    covar = ((pred_flat - pred_mean) * (target_flat - target_mean) * w).sum(1, keepdim=True) / n

    scale = (covar / (pred_var + 1e-6)).clamp(min=1e-6)
    shift = target_mean - scale * pred_mean

    err = ((scale * pred_flat + shift - target_flat) ** 2) * w
    return (err.sum(1) / n.squeeze(1)).mean()


def compute_normal_loss(pred_normals: torch.Tensor, gt_normals: torch.Tensor):
  """ compute per-pixel surface normal error in degrees
    NOTE: pred_norm and gt_norm should be torch tensors of shape (B, 3, ...)
  """
  fp, fg = pred_normals.float(), gt_normals.float()
  cos_sim = F.cosine_similarity(fp, fg, dim=1, eps=1e-6)
  valid_mask = fg.norm(dim=1) > 0.5
  loss = (1.0 - cos_sim)[valid_mask]
  
  return loss.mean() if loss.numel() else fp.sum() * 0.0

class EarlyStoppingAndCheckpointing():
  def __init__(
    self,
    save_dir: str,
    model_type: Literal['vanilla', 'additional-normal', 'additional-depth', 'additional-both'],
    mode: Literal['min', 'max'] = 'min',
    patience: int = 50,
    delta: float = 0.05,
    save_per_epoch = 10,
  ):
    self.save_dir = save_dir
    os.makedirs('eval_results', exist_ok=True)
    os.makedirs(self.save_dir, exist_ok=True)
    os.makedirs(os.path.join(self.save_dir, 'weights/model'), exist_ok=True)
    os.makedirs(os.path.join(self.save_dir, 'weights/loss-balancer'), exist_ok=True)
    
    self.epoch_since_last_improvement = 0
    self.best_evaluation_score = inf if mode == 'min' else -inf
    self.reference_score = inf if mode == 'min' else -inf
    self.epoch = 0
    
    self.model_type = model_type
    self.mode = mode
    self.patience = patience
    self.delta = delta
    self.save_per_epoch = save_per_epoch
    
  @staticmethod
  def get_postfix(reason: Literal['last', 'ckpt', 'impr'], epoch: Optional[int] = None) -> str:
    match reason:
      case 'ckpt': return f'ckpt_{epoch}'
      case 'impr': return f'best_{epoch}'
      case 'last': return f'last_{epoch}'
    
  @staticmethod
  def unpack_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v.detach().cpu().clone() for k, v in parameters.items()}
    
  def record_and_check_if_halt(
    self,
    new_evaluation_score: float,
    parameters: Dict[str, Any],
    loss_balancer_parameters: Dict[str, Any]
  ):
    self.epoch += 1
    
    if self.mode == 'min':
      improved = new_evaluation_score < self.best_evaluation_score
      improved_by_delta = new_evaluation_score < self.reference_score - self.delta
    else:
      improved = new_evaluation_score > self.best_evaluation_score
      improved_by_delta = new_evaluation_score > self.reference_score + self.delta
    
    if improved:
      self.save_weights(self.epoch, self.unpack_parameters(parameters), self.unpack_parameters(loss_balancer_parameters), 'impr')
      self.best_evaluation_score = new_evaluation_score
    elif self.is_checkpoint():
      self.save_weights(self.epoch, self.unpack_parameters(parameters), self.unpack_parameters(loss_balancer_parameters), 'ckpt')
    
    if improved_by_delta:
      self.reference_score = new_evaluation_score
      self.epoch_since_last_improvement = 0
    else:
      self.epoch_since_last_improvement += 1
      
    return self.epoch_since_last_improvement > self.patience
  
  def save_weights(
    self,
    epoch: int,
    parameters: Dict[str, Any],
    loss_balancer_parameters: Dict[str, Any],
    reason: Literal['last', 'ckpt', 'impr']
  ):
    postfix = EarlyStoppingAndCheckpointing.get_postfix(reason, epoch)
    
    ckpt_path = os.path.join(self.save_dir, f'weights/model/{self.model_type}_{postfix}.pth')
    torch.save(parameters, ckpt_path)
    
    ckpt_path_bal = os.path.join(self.save_dir, f'weights/loss-balancer/{self.model_type}_{postfix}.pth')
    torch.save(loss_balancer_parameters, ckpt_path_bal)
  
  def is_checkpoint(self) -> bool:
    return not (self.epoch % self.save_per_epoch)
