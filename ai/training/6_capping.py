import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent   # .../ai/training
AI_DIR = SCRIPT_DIR.parent                     # .../ai
PROJECT_DIR = AI_DIR.parent                    # .../vision-ai-development
LIB_DIR = AI_DIR / 'lib'

os.chdir(AI_DIR)

for p in (AI_DIR, PROJECT_DIR, LIB_DIR):
  if str(p) not in sys.path:
    sys.path.append(str(p))

print(f'Working on dir: {os.getcwd()}')

print('Importing Dependencies..')

from types import SimpleNamespace
import gc
import csv
from dotenv import load_dotenv
import argparse

import torch
import cv2
from peft import LoraConfig, get_peft_model
from ultralytics.utils.loss import SemanticSegmentationLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast
from torch.utils.data import DataLoader, Subset
import numpy as np

from rescuenet_data.rescuenet_dataset import RescueNetDataset, collate_fn
from utils.augmentations import get_augmentation_pipeline
from model.TriheadSegmentationModel import TriheadSegmentationModel
from model.UncertaintyLossWeighting import UncertaintyLossWeighting
from utils.training import SSILoss, compute_normal_loss, EarlyStoppingAndCheckpointing
from custom_types.training import AblationStudyType
from utils.eval import get_confusion_matrix_components

print('Loading variables..')

load_dotenv()

parser = argparse.ArgumentParser(description='This script is the main training regime/procedure of this research, containing all ablations.')

parser.add_argument('-tb', '--train_batch_size', type=int, default=8, help='The batch size used by the training loop.')
parser.add_argument('-vb', '--val_batch_size', type=int, default=16, help='The batch size used by validation.')
parser.add_argument('-e', '--epoch', type=int, default=50, required=True, help='Total max epochs.')
parser.add_argument('-p', '--patience', type=int, default=30, help='The patience count before the training halts after x non-significantly improving results.')
parser.add_argument('-d', '--delta', type=float, default=0.005, help='A significant increase threshold.')
parser.add_argument('-s', '--save_per_epoch', type=int, default=5, help='Checkpoints saved per x epoch.')
parser.add_argument('-dd', '--data_dir', default="/dev/shm/RescueNet", type=str, help='The parent dir of the dataset location.')
parser.add_argument('-res', '--resume', type=str, default='false', help='Specify whether to continue training from a checkpoint or not.')
parser.add_argument('-cdd', '--checkpoint_dir', type=str, default="./ckpts", help='Specify where the checkpoints are stored.')
parser.add_argument('-i_b', '--include_both', required=False, default='true', type=str, help='Specify which ablation to run. This includes Vanilla + Both. No specifications at all means all will be run sequentially.')
parser.add_argument('-i_d', '--include_depth', required=False, default='true', type=str, help='Specify which ablation to run. This includes Vanilla + Depth. No specifications at all means all will be run sequentially.')
parser.add_argument('-i_n', '--include_normal', required=False, default='true', type=str, help='Specify which ablation to run. This includes Vanilla + Normal. No specifications at all means all will be run sequentially.')
parser.add_argument('-pb', '--print_per_batch', default=100, type=int, help='')

args = parser.parse_args()

def resolve_boolean_args(arg: str | bool):
  return arg.strip().lower() == 'true' if isinstance(arg, str) else arg

continue_from_ckpt = resolve_boolean_args(args.resume)
include_depth = resolve_boolean_args(args.include_depth)
include_normal = resolve_boolean_args(args.include_normal)
include_both = resolve_boolean_args(args.include_both)

if (
  not include_depth and
  not include_normal and
  not include_both
):
  ABLATIONS = [
    'additional-both',
    'additional-normal',
    'additional-depth',
  ]
else:
  ABLATIONS = [a for a in [
    'additional-both' if include_both else None,
    'additional-normal' if include_normal else None,
    'additional-depth' if include_depth else None,
  ] if a is not None]

MODEL_WEIGHT_DIR = 'model/weights'
YOLO_WEIGHTS = f'{MODEL_WEIGHT_DIR}/yolo26m-sem.pt'
BACKGROUND_CLASS = 0
NUM_CLASSES = 11

TRAIN_BATCH_SIZE = args.train_batch_size  
VAL_BATCH_SIZE = args.val_batch_size
TRAIN_SUBSET_FRACTION = 1
VAL_SUBSET_SIZE = None

TOTAL_EPOCHS = args.epoch
TOTAL_WARMUP_STEPS = 5
TOTAL_STATIC_STEPS = 5

EPOCHS_BETWEEN_CHECKPOINT = 5

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(device_name)
print(f'Device used: {device}')

SEED = 13
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print('Defining functions..')

TASK_CONFIG: dict[str, tuple[bool, bool]] = {
  'vanilla':           (False, False),
  'additional-depth':  (True,  False),
  'additional-normal': (False, True),
  'additional-both':   (True,  True),
}

def set_training_mode(model: torch.nn.Module, mode: bool = True):
  """Sets mode, but ensures backbone BatchNorms stay frozen."""
  model.train(mode)
  
  if hasattr(model, 'yolo_backbone'):
    for m in model.yolo_backbone.modules():
      if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
        m.eval()
  
  return model

def create_peft_model(model: TriheadSegmentationModel):
  valid_target_modules = []
  
  backbone_layers = list(model.yolo_backbone.model.children())[:11]
  
  for layer_idx, layer in enumerate(backbone_layers):
    for name, module in layer.named_modules():
      if isinstance(module, torch.nn.Conv2d) and module.groups == 1:
        full_name = f"model.{layer_idx}.{name}" if name else f"model.{layer_idx}"
        valid_target_modules.append(full_name)
  
  lora_config = LoraConfig(
    r=4,
    lora_alpha=8,
    lora_dropout=0.1,
    target_modules=valid_target_modules,
    bias="none",
  )

  peft_backbone = get_peft_model(model.yolo_backbone, peft_config=lora_config).to(device)

  for name, param in peft_backbone.named_parameters():
    if 'model.17' in name:
      param.requires_grad = False
  
  peft_backbone.print_trainable_parameters()
  peft_backbone.to(device)

  model.yolo_backbone = peft_backbone
  return model.to(device)

def infuse_args(model: TriheadSegmentationModel):
  current_args = model.yolo_backbone.args if isinstance(model.yolo_backbone.args, dict) else {}
  current_args['nc'] = NUM_CLASSES
  model.yolo_backbone.args = SimpleNamespace(**current_args)

def get_model(model_type: AblationStudyType):
  include_depth, include_normals = TASK_CONFIG[model_type]

  model = TriheadSegmentationModel(
    yolo_pt_path=YOLO_WEIGHTS,
    include_depth=include_depth,
    include_normals=include_normals,
    device=device,
    slim=False
  )

  infuse_args(model)
  final_model = create_peft_model(model)
  state = torch.load(f'./train_results/{model_type}/weights/model/{model_type}.pth', map_location=device)
  final_model.load_state_dict(state, strict=True)
  final_model.merge_lora_model()
  raw_yolo_architecture = final_model.yolo_backbone
  loss_balancer = UncertaintyLossWeighting().to(device=device)
  
  balancer_state = torch.load(f'./train_results/{model_type}/weights/loss-balancer/{model_type}.pth', map_location=device)
  loss_balancer.load_state_dict(balancer_state, strict=True)
  
  set_training_mode(final_model, False)
  
  final_model.swap_to_slim()

  return raw_yolo_architecture, final_model, loss_balancer

spatial_aug, photometric_aug = get_augmentation_pipeline()

def get_dataset_and_loader(model_type: AblationStudyType):
  include_depth, include_normals = TASK_CONFIG[model_type]

  full_train_dataset = RescueNetDataset(
    data_dir=os.path.join(args.data_dir, 'train'),
    include_depth=include_depth,
    include_normals=include_normals,
    spatial_transform=spatial_aug,
    photometric_transform=photometric_aug,
    training=True
  )
  subset_size = len(full_train_dataset) // TRAIN_SUBSET_FRACTION
  indices = rng.choice(len(full_train_dataset), size=subset_size, replace=False)
  train_dataset = Subset(full_train_dataset, indices)

  val_dataset = RescueNetDataset(
    data_dir=os.path.join(args.data_dir, 'val'),
    include_depth=include_depth,
    include_normals=include_normals
  )
  if VAL_SUBSET_SIZE is not None:
    val_dataset = Subset(val_dataset, list(range(VAL_SUBSET_SIZE)))

  train_loader = DataLoader(
    train_dataset,
    batch_size=TRAIN_BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    persistent_workers=True,
    num_workers=8,
    pin_memory=True,
    prefetch_factor=2
  )

  val_loader = DataLoader(
    val_dataset,
    batch_size=VAL_BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    persistent_workers=True,
    num_workers=4,
    pin_memory=True,
    prefetch_factor=2
  )

  return {
    'train': (train_dataset, train_loader),
    'val': (val_dataset, val_loader),
  }

def build_checkpoint_path(model_type: AblationStudyType):
  return os.path.join(args.checkpoint_dir, 'slim', f'{model_type}-checkpoint.pt')

def save_checkpoint(
  epoch: int,
  model: torch.nn.Module,
  loss_balancer: torch.nn.Module,
  optimizer: torch.optim.AdamW,
  early_stopping: EarlyStoppingAndCheckpointing,
  scheduler: torch.optim.lr_scheduler.SequentialLR,
  model_type: AblationStudyType
):
  os.makedirs(os.path.dirname(build_checkpoint_path(model_type)), exist_ok=True)

  torch.save({
    'epoch': epoch,
    'model': model.state_dict(),
    'loss_balancer': loss_balancer.state_dict(),
    'optimizer': optimizer.state_dict(),
    'scheduler': scheduler.state_dict(),
    'early_stopping': {
      k: getattr(early_stopping, k) for k in (
        'epoch', 'best_evaluation_score', 'reference_score', 'epoch_since_last_improvement')
    },
    'torch_rng': torch.get_rng_state(),
    'cuda_rng': torch.cuda.get_rng_state_all()
  }, build_checkpoint_path(model_type))

print('Start training - ablation study')

HISTORY_HEADER = [
  'epoch',
  'train_loss',
  'train_seg_loss',
  'train_weighted_seg_loss',
  'train_depth_loss',
  'train_weighted_depth_loss',
  'train_normal_loss',
  'train_weighted_normal_loss',
  'train_pixel_accuracy',
  *[f'train_iou_class_{i}' for i in range(NUM_CLASSES)],
  'train_mIoU',
  'val_loss',
  'val_seg_loss',
  'val_weighted_seg_loss',
  'val_depth_loss',
  'val_weighted_depth_loss',
  'val_normal_loss',
  'val_weighted_normal_loss',
  'val_pixel_accuracy',
  *[f'val_iou_class_{i}' for i in range(NUM_CLASSES)],
  'val_mIoU',
]

def summarize_epoch(loss_sums: list, n_batches: int, tp, fp, fn):
  iou = tp / (tp + fp + fn + 1e-6)
  pixel_acc = tp.sum() / (tp.sum() + fn.sum())
  n_losses = len(loss_sums)

  packed = torch.cat([
    torch.stack(loss_sums) / n_batches,
    iou.mean().unsqueeze(0),
    pixel_acc.unsqueeze(0),
    iou,
  ]).tolist()

  return packed[:n_losses], packed[n_losses], packed[n_losses + 1], packed[n_losses + 2:]

def truncate_history_csv(csv_filename: str, last_epoch: int):
  """On resume, drop rows logged after the checkpoint's epoch so they aren't written twice.
  Only the latest run in the file (rows after the last header) is touched."""
  if not os.path.exists(csv_filename):
    with open(csv_filename, mode='w', newline='') as file:
      csv.writer(file).writerow(HISTORY_HEADER)
    return

  with open(csv_filename, mode='r', newline='') as file:
    rows = list(csv.reader(file))

  header_idxs = [i for i, r in enumerate(rows) if r[:1] == ['epoch']]
  start = header_idxs[-1] + 1 if header_idxs else 0
  kept = rows[:start] + [r for r in rows[start:] if r and int(r[0]) <= last_epoch]

  with open(csv_filename, mode='w', newline='') as file:
    csv.writer(file).writerows(kept)

def run_ablation(model_type: AblationStudyType):
  dataset_and_loader = get_dataset_and_loader(model_type)
  raw_yolo_architecture, final_model, loss_balancer = get_model(model_type)
  trainable = [n for n, p in final_model.named_parameters() if p.requires_grad]
  assert trainable and all(n.startswith(('normal_head', 'depth_head')) for n in trainable), trainable[:5]
  include_depth, include_normals = TASK_CONFIG[model_type]

  optimizer = AdamW(
    [
      {'params': [p for p in final_model.parameters() if p.requires_grad], 'weight_decay': 5e-2},
      {'params': list(loss_balancer.parameters()), 'weight_decay': 0.0},
    ],
    lr=2e-4 * (TRAIN_BATCH_SIZE / 4) ** 0.5,
  )
  trainable_params = [p for g in optimizer.param_groups for p in g['params']]
  
  scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[
      torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: min((step + 1) / TOTAL_WARMUP_STEPS, 1.0)
      ),
      torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda _: 1.0
      ),
      CosineAnnealingLR(
        optimizer,
        T_max=max(1, TOTAL_EPOCHS - TOTAL_WARMUP_STEPS - TOTAL_STATIC_STEPS),
        eta_min=1e-6
      )
    ],
    milestones=[TOTAL_WARMUP_STEPS, TOTAL_WARMUP_STEPS+TOTAL_STATIC_STEPS]
  )

  seg_loss_criterion = SemanticSegmentationLoss(raw_yolo_architecture)
  seg_loss_criterion.ce = torch.nn.CrossEntropyLoss(ignore_index=255)
  depth_loss_criterion = SSILoss()

  early_stopping = EarlyStoppingAndCheckpointing(
    './results/slim',
    model_type,
    mode='max',
    patience=args.patience,
    delta=args.delta,
    save_per_epoch=args.save_per_epoch
  )

  train_loader = dataset_and_loader['train'][1]
  val_loader = dataset_and_loader['val'][1]

  epoch_history = []
  train_loss_history = []
  val_loss_history = []
  
  os.makedirs('eval_results/slim', exist_ok=True)
  csv_filename = f"eval_results/slim/{model_type}_loss_history.csv"
  
  if not continue_from_ckpt:
    with open(csv_filename, mode='a', newline='') as file:
      writer = csv.writer(file)
      writer.writerow(HISTORY_HEADER)
    start_epoch = 1
  else:
    try:
      ckpt = torch.load(build_checkpoint_path(model_type), map_location=device, weights_only=False)
      final_model.load_state_dict(ckpt['model'])
      loss_balancer.load_state_dict(ckpt['loss_balancer'])
      optimizer.load_state_dict(ckpt['optimizer'])
      scheduler.load_state_dict(ckpt['scheduler'])
      for k, v in ckpt['early_stopping'].items(): setattr(early_stopping, k, v)
      torch.set_rng_state(ckpt['torch_rng'].cpu())
      torch.cuda.set_rng_state_all(s.cpu() for s in ckpt['cuda_rng'])
      start_epoch = ckpt['epoch'] + 1
      truncate_history_csv(csv_filename, ckpt['epoch'])
    except FileNotFoundError:
      with open(csv_filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(HISTORY_HEADER)
      start_epoch = 1
  
  for epoch in range(start_epoch, TOTAL_EPOCHS + 1):
    epoch_train_loss = torch.zeros((), device=device) 
    epoch_train_seg_loss = torch.zeros((), device=device)
    epoch_weighted_train_seg_loss = torch.zeros((), device=device)
    epoch_train_depth_loss = torch.zeros((), device=device)
    epoch_weighted_train_depth_loss = torch.zeros((), device=device)
    epoch_train_normal_loss = torch.zeros((), device=device)
    epoch_weighted_train_normal_loss = torch.zeros((), device=device)

    set_training_mode(final_model, True)
    
    train_tp = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
    train_fp = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
    train_fn = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
    num_train_batches = 0

    for batch_idx, (batch_images, batch_targets) in enumerate(train_loader, 1):
      optimizer.zero_grad(set_to_none=True)

      with autocast(device_type=device_name, dtype=torch.bfloat16):
        batch_images = batch_images.to(device, non_blocking=True)
        segmentation_out, depth_out, normal_out = final_model(batch_images)


        true_segmentation_map = batch_targets[0]
        true_segmentation_map['semantic_mask'] = true_segmentation_map['semantic_mask'].to(device, non_blocking=True)
        
        true_depth_map = batch_targets[1]['depth'].to(device=device, non_blocking=True) if include_depth else None
        true_surface_normals = batch_targets[2]['normals'].to(device=device, non_blocking=True) if include_normals else None

        seg_loss, _ = seg_loss_criterion(segmentation_out, true_segmentation_map)
        seg_loss /= batch_images.shape[0]
        
        tp, fp, fn = get_confusion_matrix_components(
          preds=segmentation_out,
          target=true_segmentation_map['semantic_mask'],
          nc=NUM_CLASSES,
          device=device
        )
        
        train_tp += tp
        train_fp += fp
        train_fn += fn
        
        depth_loss = depth_loss_criterion(depth_out, true_depth_map) if include_depth else torch.tensor(0.0, device=device)
        normal_loss = compute_normal_loss(normal_out, true_surface_normals) if include_normals else torch.tensor(0.0, device=device)

        weighted_seg_loss = seg_loss
        weighted_depth_loss = depth_loss
        weighted_normal_loss = normal_loss

        loss_total, weighted_seg_loss, weighted_depth_loss, weighted_normal_loss = loss_balancer(
          None,
          depth_loss if include_depth else None,
          normal_loss if include_normals else None
        )

      if not torch.isfinite(loss_total):
        optimizer.zero_grad(set_to_none=True)
        continue

      loss_total.backward()
      torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
      optimizer.step()
      num_train_batches += 1

      epoch_train_loss += loss_total.mean().detach()
      epoch_train_seg_loss += seg_loss.mean().detach()
      epoch_weighted_train_seg_loss += weighted_seg_loss.mean().detach()
      epoch_train_depth_loss += depth_loss.mean().detach()
      epoch_weighted_train_depth_loss += weighted_depth_loss.mean().detach()
      epoch_train_normal_loss += normal_loss.mean().detach()
      epoch_weighted_train_normal_loss += weighted_normal_loss.mean().detach()

      if batch_idx % args.print_per_batch == 0:
        print(
          f"Epoch [{epoch:03d}/{TOTAL_EPOCHS:03d}] Batch [{batch_idx:04d}/{len(train_loader):04d}] | "
          f"Batch Train Loss: {loss_total.item():.4f} │ "
          f"LR: {optimizer.param_groups[0]['lr']:.2e}", end='\r', flush=True
        )


    scheduler.step()

    (
      (avg_train_loss, avg_train_seg_loss, avg_weighted_train_seg_loss, avg_train_depth_loss,
       avg_weighted_train_depth_loss, avg_train_normal_loss, avg_weighted_train_normal_loss),
      mean_train_iou, train_pixel_accuracy, train_iou,
    ) = summarize_epoch(
      [epoch_train_loss, epoch_train_seg_loss, epoch_weighted_train_seg_loss, epoch_train_depth_loss,
       epoch_weighted_train_depth_loss, epoch_train_normal_loss, epoch_weighted_train_normal_loss],
      max(num_train_batches, 1), train_tp, train_fp, train_fn
    )

    epoch_val_loss = torch.zeros((), device=device)
    epoch_val_seg_loss = torch.zeros((), device=device)
    epoch_weighted_val_seg_loss = torch.zeros((), device=device)
    epoch_val_depth_loss = torch.zeros((), device=device)
    epoch_weighted_val_depth_loss = torch.zeros((), device=device)
    epoch_val_normal_loss = torch.zeros((), device=device)
    epoch_weighted_val_normal_loss = torch.zeros((), device=device)

    set_training_mode(final_model, False)
    final_model.yolo_backbone.eval()
    with torch.no_grad():
      val_tp = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
      val_fp = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
      val_fn = torch.zeros(NUM_CLASSES, dtype=torch.long, device=device)
      
      for batch_images_val, batch_targets_val in val_loader:
        with autocast(device_type=device_name, dtype=torch.bfloat16):
          batch_images_val = batch_images_val.to(device, non_blocking=True)
          segmentation_out, depth_out, normal_out = final_model(batch_images_val)
          
          
          true_segmentation_map = batch_targets_val[0]
          true_segmentation_map['semantic_mask'] = true_segmentation_map['semantic_mask'].to(device, non_blocking=True)
          
          true_depth_map = batch_targets_val[1]['depth'].to(device=device, non_blocking=True) if include_depth else None
          true_surface_normals = batch_targets_val[2]['normals'].to(device=device, non_blocking=True) if include_normals else None

          seg_loss, _ = seg_loss_criterion(segmentation_out, true_segmentation_map)
          
          tp, fp, fn = get_confusion_matrix_components(
            preds=segmentation_out,
            target=true_segmentation_map['semantic_mask'],
            nc=NUM_CLASSES,
            device=device
          )
          
          val_tp += tp
          val_fp += fp
          val_fn += fn
          
          seg_loss /= batch_images_val.shape[0]
          depth_loss = depth_loss_criterion(depth_out, true_depth_map) if include_depth else torch.tensor(0.0, device=device)
          normal_loss = compute_normal_loss(normal_out, true_surface_normals) if include_normals else torch.tensor(0.0, device=device)

          weighted_seg_loss = seg_loss
          weighted_depth_loss = depth_loss
          weighted_normal_loss = normal_loss

          val_loss_total, weighted_seg_loss, weighted_depth_loss, weighted_normal_loss = loss_balancer(
            None,
            depth_loss if include_depth else None,
            normal_loss if include_normals else None
          )

          epoch_val_loss += val_loss_total.mean().detach()
          epoch_val_seg_loss += seg_loss.mean().detach()
          epoch_weighted_val_seg_loss += weighted_seg_loss.mean().detach()
          epoch_val_depth_loss += depth_loss.mean().detach()
          epoch_weighted_val_depth_loss += weighted_depth_loss.mean().detach()
          epoch_val_normal_loss += normal_loss.mean().detach()
          epoch_weighted_val_normal_loss += weighted_normal_loss.mean().detach()

    (
      (avg_val_loss, avg_val_seg_loss, avg_weighted_val_seg_loss, avg_val_depth_loss,
       avg_weighted_val_depth_loss, avg_val_normal_loss, avg_weighted_val_normal_loss),
      mean_val_iou, val_pixel_accuracy, val_iou,
    ) = summarize_epoch(
      [epoch_val_loss, epoch_val_seg_loss, epoch_weighted_val_seg_loss, epoch_val_depth_loss,
       epoch_weighted_val_depth_loss, epoch_val_normal_loss, epoch_weighted_val_normal_loss],
      len(val_loader), val_tp, val_fp, val_fn
    )
    

    # Record the metrics
    epoch_history.append(epoch)
    train_loss_history.append({
      'loss': avg_train_loss,
      'seg_loss': avg_train_seg_loss,
      'weighted_seg_loss': avg_weighted_train_seg_loss,
      'depth_loss': avg_train_depth_loss,
      'weighted_depth_loss': avg_weighted_train_depth_loss,
      'normal_loss': avg_train_normal_loss,
      'weighted_normal_loss': avg_weighted_train_normal_loss,
      'iou_per_class': train_iou,
      'mean_iou': mean_train_iou,
      'pixel_accuracy': train_pixel_accuracy,
    })
    val_loss_history.append({
      'loss': avg_val_loss,
      'seg_loss': avg_val_seg_loss,
      'weighted_seg_loss': avg_weighted_val_seg_loss,
      'depth_loss': avg_val_depth_loss,
      'weighted_depth_loss': avg_weighted_val_depth_loss,
      'normal_loss': avg_val_normal_loss,
      'weighted_normal_loss': avg_weighted_val_normal_loss,
      'iou_per_class': val_iou,
      'mean_iou': mean_val_iou,
      'pixel_accuracy': val_pixel_accuracy
    })

    train_row, val_row = train_loss_history[-1], val_loss_history[-1]
    with open(csv_filename, mode='a', newline='') as file:
      csv.writer(file).writerow([
        epoch,
        train_row['loss'],
        train_row['seg_loss'],
        train_row['weighted_seg_loss'],
        train_row['depth_loss'],
        train_row['weighted_depth_loss'],
        train_row['normal_loss'],
        train_row['weighted_normal_loss'],
        train_row['pixel_accuracy'],
        *train_row['iou_per_class'],
        train_row['mean_iou'],
        val_row['loss'],
        val_row['seg_loss'],
        val_row['weighted_seg_loss'],
        val_row['depth_loss'],
        val_row['weighted_depth_loss'],
        val_row['normal_loss'],
        val_row['weighted_normal_loss'],
        val_row['pixel_accuracy'],
        *val_row['iou_per_class'],
        val_row['mean_iou'],
      ])

    val_metric = 0.0
    if include_normals:
      val_metric -= avg_val_normal_loss
    if include_depth:
      val_metric -= avg_val_depth_loss 
    
    halt = early_stopping.record_and_check_if_halt(
      val_metric,
      final_model.state_dict(),
      loss_balancer.state_dict()
    )
    
    if epoch % EPOCHS_BETWEEN_CHECKPOINT == 0:
      save_checkpoint(
        epoch=epoch,
        model=final_model,
        loss_balancer=loss_balancer,
        optimizer=optimizer,
        early_stopping=early_stopping,
        scheduler=scheduler,
        model_type=model_type
      )
    
    print(
      f"Epoch [{epoch:03d}/{TOTAL_EPOCHS:03d}] Batch [{batch_idx:04d}/{len(train_loader):04d}] | "
      f"LR: {optimizer.param_groups[0]['lr']:.6f}\n",
      f"============================================\n"
      f"---TRAINING---\n"
      f"- Total Loss: {avg_train_loss:.4f}\n"
      f"- Seg | Weighted: {avg_train_seg_loss:.4f} | {avg_weighted_train_seg_loss:.4f}\n"
      f"- Depth | Weighted: {avg_train_depth_loss:.4f} | {avg_weighted_train_depth_loss:.4f}\n"
      f"- Norm | Weighted: {avg_train_normal_loss:.4f} | {avg_weighted_train_normal_loss:.4f}\n"
      f"- mIoU: {mean_train_iou:.4f}\n"
      f"- Pixel Accuracy: {train_pixel_accuracy:.4f}\n"
      f"============================================\n"
      f"---VALIDATION---\n"
      f"- Total Loss: {avg_val_loss:.4f}\n"
      f"- Seg | Weighted: {avg_val_seg_loss:.4f} | {avg_weighted_val_seg_loss:.4f}\n"
      f"- Depth | Weighted: {avg_val_depth_loss:.4f} | {avg_weighted_val_depth_loss:.4f}\n"
      f"- Norm | Weighted: {avg_val_normal_loss:.4f} | {avg_weighted_val_normal_loss:.4f}\n"
      f"- mIoU: {mean_val_iou:.4f}\n"
      f"- Pixel Accuracy: {val_pixel_accuracy:.4f}\n"
      f"============================================\n"
      f"---PENALTY TERMS---\n"
      f"Segmentation Penalty Term: {loss_balancer.alpha.item():.4f}\n"
      f"Depth Penalty Term: {loss_balancer.beta.item():.4f}\n"
      f"Surface Normal Penalty Term: {loss_balancer.gamma.item():.4f}\n",
      flush=True
    )

    if halt:
      break

  early_stopping.save_weights(
    epoch,
    final_model.state_dict(),
    loss_balancer.state_dict(),
    'last'
  )

if __name__ == "__main__":
  for model_type in ABLATIONS:
    # Cleanup
    if torch.cuda.is_available():
      alloc_before = torch.cuda.memory_allocated() / (1024 ** 3)
      res_before = torch.cuda.memory_reserved() / (1024 ** 3)

    run_ablation(model_type)

    gc.collect()

    if torch.cuda.is_available():
      torch.cuda.synchronize()
      torch.cuda.empty_cache()
      torch.cuda.ipc_collect()

      alloc_after = torch.cuda.memory_allocated() / (1024 ** 3)
      res_after = torch.cuda.memory_reserved() / (1024 ** 3)

      print(f"VRAM Allocated: {alloc_before:.2f} GB  ->  {alloc_after:.2f} GB")
      print(f"VRAM Reserved:  {res_before:.2f} GB  ->  {res_after:.2f} GB")
      print("✅ PyTorch CUDA cache successfully flushed!")
    else:
      print("⚠️ CUDA not detected. Only system RAM was flushed.")