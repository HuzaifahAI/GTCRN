import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
import numpy as np
import os
import json
import argparse
from pathlib import Path
import logging
from tqdm import tqdm
import wandb
from typing import Tuple, Dict, Any

# Import your GTCRN model
# Make sure the gtcrn_model.py file is in the same directory or adjust the import path
try:
    from enhanced_gtcrn import GTCRN
except ImportError:
    print("Error: Could not import GTCRN model. Make sure gtcrn_model.py is in the same directory.")
    print("Or paste the GTCRN model code at the top of this file.")
    exit(1)


class AudioDataset(Dataset):
    """Dataset for audio enhancement training"""
    
    def __init__(self, clean_dir: str, noisy_dir: str, file_list: list = None,
                 sr: int = 16000, segment_length: int = 16000, train: bool = True):
        self.clean_dir = Path(clean_dir)
        self.noisy_dir = Path(noisy_dir)
        self.sr = sr
        self.segment_length = segment_length
        self.train = train
        
        # Get all audio files
        all_clean_files = sorted(list(self.clean_dir.glob("*.wav")))
        all_noisy_files = sorted(list(self.noisy_dir.glob("*.wav")))
        
        # Get filenames without extensions for matching
        clean_names = {f.stem: f for f in all_clean_files}
        noisy_names = {f.stem: f for f in all_noisy_files}
        
        # Find matching files
        common_names = set(clean_names.keys()) & set(noisy_names.keys())
        
        if file_list is not None:
            # Use provided file list (for train/val split)
            common_names = set(file_list) & common_names
        
        self.clean_files = [clean_names[name] for name in sorted(common_names)]
        self.noisy_files = [noisy_names[name] for name in sorted(common_names)]
        
        assert len(self.clean_files) == len(self.noisy_files), \
            "Number of clean and noisy files must match"
        
        print(f"Found {len(self.clean_files)} matching audio pairs")
    
    def __len__(self):
        return len(self.clean_files)
    
    def __getitem__(self, idx):
        clean_path = self.clean_files[idx]
        noisy_path = self.noisy_files[idx]
        
        # Load audio
        clean_audio, _ = torchaudio.load(clean_path)
        noisy_audio, _ = torchaudio.load(noisy_path)
        
        # Convert to mono if needed
        if clean_audio.shape[0] > 1:
            clean_audio = clean_audio.mean(dim=0, keepdim=True)
        if noisy_audio.shape[0] > 1:
            noisy_audio = noisy_audio.mean(dim=0, keepdim=True)
        
        # Ensure consistent length for batching
        if clean_audio.shape[1] > self.segment_length:
            if self.train:
                # Random crop during training
                start_idx = np.random.randint(0, clean_audio.shape[1] - self.segment_length)
            else:
                # Take first segment during validation for reproducibility
                start_idx = 0
            clean_audio = clean_audio[:, start_idx:start_idx + self.segment_length]
            noisy_audio = noisy_audio[:, start_idx:start_idx + self.segment_length]
        
        # Pad if too short
        if clean_audio.shape[1] < self.segment_length:
            pad_length = self.segment_length - clean_audio.shape[1]
            clean_audio = torch.nn.functional.pad(clean_audio, (0, pad_length))
            noisy_audio = torch.nn.functional.pad(noisy_audio, (0, pad_length))
        
        return {
            'clean': clean_audio.squeeze(0),  # (T,)
            'noisy': noisy_audio.squeeze(0),  # (T,)
            'filename': clean_path.stem
        }


class AudioEnhancementLoss(nn.Module):
    """Combined loss for audio enhancement"""
    
    def __init__(self, alpha=0.1, beta=0.1):
        super().__init__()
        self.alpha = alpha  # spectral loss weight
        self.beta = beta    # perceptual loss weight
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        
    def stft_loss(self, pred, target, n_fft=512, hop_length=256):
        """STFT-based frequency domain loss"""
        window = torch.hann_window(n_fft).to(pred.device)
        
        pred_stft = torch.stft(pred, n_fft, hop_length, n_fft, window, 
                              return_complex=True)
        target_stft = torch.stft(target, n_fft, hop_length, n_fft, window, 
                                return_complex=True)
        
        # Magnitude loss
        pred_mag = torch.abs(pred_stft)
        target_mag = torch.abs(target_stft)
        mag_loss = self.l1_loss(pred_mag, target_mag)
        
        # Complex loss
        complex_loss = self.l1_loss(pred_stft.real, target_stft.real) + \
                      self.l1_loss(pred_stft.imag, target_stft.imag)
        
        return mag_loss + complex_loss
    
    def forward(self, pred, target):
        # Time domain loss
        time_loss = self.l1_loss(pred, target)
        
        # Frequency domain loss
        freq_loss = self.stft_loss(pred, target)
        
        total_loss = time_loss + self.alpha * freq_loss
        
        return total_loss, {
            'time_loss': time_loss.item(),
            'freq_loss': freq_loss.item(),
            'total_loss': total_loss.item()
        }


def compute_metrics(pred, target):
    """Compute evaluation metrics"""
    # SI-SNR (Scale-Invariant Signal-to-Noise Ratio)
    def si_snr(s1, s2, eps=1e-8):
        s1 = s1 - s1.mean(dim=-1, keepdim=True)
        s2 = s2 - s2.mean(dim=-1, keepdim=True)
        s2_s1 = (s2 * s1).sum(dim=-1, keepdim=True) * s1 / (s1 * s1).sum(dim=-1, keepdim=True)
        e_noise = s2 - s2_s1
        return 20 * torch.log10((s2_s1 * s2_s1).sum(dim=-1) / ((e_noise * e_noise).sum(dim=-1) + eps) + eps)
    
    # PESQ would require pesq library: pip install pesq
    # For now, we'll use SI-SNR as the main metric
    sisnr = si_snr(pred, target).mean()
    
    return {'si_snr': sisnr.item()}


def setup_logging(log_dir: str):
    """Setup logging configuration"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'training.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def save_checkpoint(model, optimizer, scheduler, epoch, loss, save_path):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
    }
    torch.save(checkpoint, save_path)


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint['epoch'], checkpoint['loss']


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_metrics = {}
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, batch in enumerate(pbar):
        clean = batch['clean'].to(device)  # (B, T)
        noisy = batch['noisy'].to(device)  # (B, T)
        
        # Convert to STFT domain
        window = torch.hann_window(512).pow(0.5).to(device)
        noisy_stft_complex = torch.stft(noisy, 512, 256, 512, window, return_complex=True)
        clean_stft_complex = torch.stft(clean, 512, 256, 512, window, return_complex=True)
        
        # Convert to real/imaginary format for GTCRN model (B, F, T, 2)
        noisy_stft = torch.stack([noisy_stft_complex.real, noisy_stft_complex.imag], dim=-1)
        clean_stft = torch.stack([clean_stft_complex.real, clean_stft_complex.imag], dim=-1)
        
        # Forward pass
        optimizer.zero_grad()
        enhanced_stft = model(noisy_stft)  # (B, F, T, 2)
        
        # Convert back to time domain
        # Convert from (B, F, T, 2) to complex tensor for istft
        enhanced_complex = torch.complex(enhanced_stft[..., 0], enhanced_stft[..., 1])
        enhanced = torch.istft(enhanced_complex, 512, 256, 512, window)
        
        # Trim to match original length
        min_len = min(enhanced.shape[1], clean.shape[1])
        enhanced = enhanced[:, :min_len]
        clean = clean[:, :min_len]
        
        # Compute loss
        loss, loss_dict = criterion(enhanced, clean)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        for k, v in loss_dict.items():
            total_metrics[k] = total_metrics.get(k, 0) + v
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{total_loss/(batch_idx+1):.4f}'
        })
    
    # Average metrics
    avg_metrics = {k: v/len(train_loader) for k, v in total_metrics.items()}
    return avg_metrics


def validate_epoch(model, val_loader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    total_loss = 0
    total_metrics = {}
    all_si_snr = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
            clean = batch['clean'].to(device)
            noisy = batch['noisy'].to(device)
            
            # Convert to STFT domain
            window = torch.hann_window(512).pow(0.5).to(device)
            noisy_stft_complex = torch.stft(noisy, 512, 256, 512, window, return_complex=True)
            clean_stft_complex = torch.stft(clean, 512, 256, 512, window, return_complex=True)
            
            # Convert to real/imaginary format for GTCRN model (B, F, T, 2)
            noisy_stft = torch.stack([noisy_stft_complex.real, noisy_stft_complex.imag], dim=-1)
            clean_stft = torch.stack([clean_stft_complex.real, clean_stft_complex.imag], dim=-1)
            
            # Forward pass
            enhanced_stft = model(noisy_stft)
            
            # Convert back to time domain
            # Convert from (B, F, T, 2) to complex tensor for istft
            enhanced_complex = torch.complex(enhanced_stft[..., 0], enhanced_stft[..., 1])
            enhanced = torch.istft(enhanced_complex, 512, 256, 512, window)
            
            # Trim to match original length
            min_len = min(enhanced.shape[1], clean.shape[1])
            enhanced = enhanced[:, :min_len]
            clean = clean[:, :min_len]
            
            # Compute loss
            loss, loss_dict = criterion(enhanced, clean)
            total_loss += loss.item()
            
            # Compute metrics
            metrics = compute_metrics(enhanced, clean)
            all_si_snr.append(metrics['si_snr'])
            
            for k, v in loss_dict.items():
                total_metrics[k] = total_metrics.get(k, 0) + v
    
    # Average metrics
    avg_metrics = {k: v/len(val_loader) for k, v in total_metrics.items()}
    avg_metrics['si_snr'] = np.mean(all_si_snr)
    
    return avg_metrics


def create_train_val_split(clean_dir: str, noisy_dir: str, val_split: float = 0.2, seed: int = 42):
    """Create train/validation split from audio directories"""
    clean_dir = Path(clean_dir)
    noisy_dir = Path(noisy_dir)
    
    # Get all audio files
    clean_files = set(f.stem for f in clean_dir.glob("*.wav"))
    noisy_files = set(f.stem for f in noisy_dir.glob("*.wav"))
    
    # Find matching files
    common_files = sorted(list(clean_files & noisy_files))
    
    if len(common_files) == 0:
        raise ValueError("No matching clean and noisy files found!")
    
    print(f"Found {len(common_files)} matching audio pairs")
    
    # Split data
    np.random.seed(seed)
    np.random.shuffle(common_files)
    
    val_size = int(len(common_files) * val_split)
    train_files = common_files[val_size:]
    val_files = common_files[:val_size]
    
    print(f"Train split: {len(train_files)} files")
    print(f"Validation split: {len(val_files)} files")
    
    return train_files, val_files


def main(args):
    """Main training function"""
    # Setup logging
    logger = setup_logging(args.log_dir)
    logger.info(f"Starting training with args: {args}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Initialize wandb if enabled
    if args.use_wandb:
        wandb.init(project="gtcrn-audio-enhancement", config=vars(args))
    
    # Create train/validation split
    train_files, val_files = create_train_val_split(
        args.clean_dir, args.noisy_dir, args.val_split, args.seed
    )
    
    # Create datasets
    train_dataset = AudioDataset(
        clean_dir=args.clean_dir,
        noisy_dir=args.noisy_dir,
        file_list=train_files,
        sr=args.sr,
        segment_length=args.segment_length,
        train=True
    )
    
    val_dataset = AudioDataset(
        clean_dir=args.clean_dir,
        noisy_dir=args.noisy_dir,
        file_list=val_files,
        sr=args.sr,
        segment_length=args.segment_length,
        train=False
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Validation dataset size: {len(val_dataset)}")
    
    # Initialize model
    model = GTCRN().to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Initialize criterion and optimizer
    criterion = AudioEnhancementLoss(alpha=args.alpha, beta=args.beta)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Initialize scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5
    )
    
    # Load checkpoint if specified
    start_epoch = 0
    if args.resume_checkpoint:
        start_epoch, _ = load_checkpoint(args.resume_checkpoint, model, optimizer, scheduler)
        logger.info(f"Resumed training from epoch {start_epoch}")
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, args.num_epochs):
        logger.info(f"Epoch {epoch+1}/{args.num_epochs}")
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch+1)
        logger.info(f"Train metrics: {train_metrics}")
        
        # Validate
        val_metrics = validate_epoch(model, val_loader, criterion, device)
        logger.info(f"Validation metrics: {val_metrics}")
        
        # Update scheduler
        scheduler.step(val_metrics['total_loss'])
        
        # Log to wandb
        if args.use_wandb:
            wandb.log({
                'epoch': epoch+1,
                'train_loss': train_metrics['total_loss'],
                'val_loss': val_metrics['total_loss'],
                'val_si_snr': val_metrics['si_snr'],
                'learning_rate': optimizer.param_groups[0]['lr']
            })
        
        # Save checkpoint
        checkpoint_dir = Path(args.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save latest checkpoint
        save_checkpoint(
            model, optimizer, scheduler, epoch+1, val_metrics['total_loss'],
            checkpoint_dir / 'latest.pth'
        )
        
        # Save best checkpoint
        if val_metrics['total_loss'] < best_val_loss:
            best_val_loss = val_metrics['total_loss']
            save_checkpoint(
                model, optimizer, scheduler, epoch+1, val_metrics['total_loss'],
                checkpoint_dir / 'best.pth'
            )
            logger.info(f"New best model saved with validation loss: {best_val_loss:.4f}")
        
        # Save periodic checkpoint
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch+1, val_metrics['total_loss'],
                checkpoint_dir / f'epoch_{epoch+1}.pth'
            )
    
    logger.info("Training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GTCRN Audio Enhancement Model")
    
    # Data arguments
    parser.add_argument('--clean_dir', type=str, required=True,
                       help='Directory containing clean audio files')
    parser.add_argument('--noisy_dir', type=str, required=True,
                       help='Directory containing noisy audio files')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Fraction of data to use for validation (0.0-1.0)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for train/val split')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--alpha', type=float, default=0.1,
                       help='Spectral loss weight')
    parser.add_argument('--beta', type=float, default=0.1,
                       help='Perceptual loss weight')
    
    # Audio arguments
    parser.add_argument('--sr', type=int, default=16000,
                       help='Sample rate')
    parser.add_argument('--segment_length', type=int, default=16000,
                       help='Length of audio segments for training')
    
    # System arguments
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loader workers')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='Directory to save logs')
    parser.add_argument('--save_every', type=int, default=10,
                       help='Save checkpoint every N epochs')
    
    # Resume training
    parser.add_argument('--resume_checkpoint', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    
    # Logging
    parser.add_argument('--use_wandb', action='store_true',
                       help='Use Weights & Biases for logging')
    
    args = parser.parse_args()
    main(args)