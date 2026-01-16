import torch
import torchaudio
import numpy as np
import argparse
from pathlib import Path
import logging
from tqdm import tqdm
import soundfile as sf
from typing import Optional, Union
import warnings
import time

# ONNX Runtime import (optional)
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("ONNX Runtime not installed. Only PyTorch backend will be available.")
    print("Install with: pip install onnxruntime")

# Import your GTCRN model (for PyTorch backend)
try:
    from gtcrn_model import GTCRN
    PYTORCH_MODEL_AVAILABLE = True
except ImportError:
    PYTORCH_MODEL_AVAILABLE = False
    print("Warning: Could not import GTCRN model. PyTorch backend will not be available.")

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


class GTCRNInference:
    """GTCRN Model Inference Class with PyTorch and ONNX support"""
    
    def __init__(self, checkpoint_path: str, device: str = 'auto', backend: str = 'auto'):
        """
        Initialize GTCRN inference
        
        Args:
            checkpoint_path: Path to trained model checkpoint (.pth or .onnx)
            device: Device to run inference on ('auto', 'cpu', 'cuda')
            backend: Backend to use ('auto', 'pytorch', 'onnx')
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = self._setup_device(device)
        self.backend = self._determine_backend(backend)
        self.sr = 16000  # Expected sample rate
        
        # Load model based on backend
        if self.backend == 'pytorch':
            self.model = self._load_pytorch_model()
            self.model_inference = self._pytorch_inference
        elif self.backend == 'onnx':
            self.ort_session = self._load_onnx_model()
            self.model_inference = self._onnx_inference
        
        print(f"Model loaded successfully using {self.backend.upper()} backend on {self.device}")
        
        if self.backend == 'pytorch':
            print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def _setup_device(self, device: str) -> str:
        """Setup computation device"""
        if device == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            else:
                return 'cpu'
        return device
    
    def _determine_backend(self, backend: str) -> str:
        """Determine which backend to use"""
        if backend == 'auto':
            # Auto-detect based on file extension
            if self.checkpoint_path.suffix.lower() == '.onnx':
                if not ONNX_AVAILABLE:
                    raise RuntimeError("ONNX model detected but onnxruntime not installed. Install with: pip install onnxruntime")
                return 'onnx'
            else:
                if not PYTORCH_MODEL_AVAILABLE:
                    raise RuntimeError("PyTorch model detected but GTCRN model not available. Make sure gtcrn_model.py is in the same directory.")
                return 'pytorch'
        
        elif backend == 'onnx':
            if not ONNX_AVAILABLE:
                raise RuntimeError("ONNX backend requested but onnxruntime not installed. Install with: pip install onnxruntime")
            return 'onnx'
        
        elif backend == 'pytorch':
            if not PYTORCH_MODEL_AVAILABLE:
                raise RuntimeError("PyTorch backend requested but GTCRN model not available.")
            return 'pytorch'
        
        else:
            raise ValueError(f"Unknown backend: {backend}. Choose from 'auto', 'pytorch', 'onnx'")
    
    def _load_pytorch_model(self) -> torch.nn.Module:
        """Load PyTorch model from checkpoint"""
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        
        # Initialize model
        model = GTCRN()
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded PyTorch checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        else:
            model.load_state_dict(checkpoint)
            print("Loaded PyTorch model state dict")
        
        model.to(self.device)
        model.eval()
        return model
    
    def _load_onnx_model(self):
        """Load ONNX model"""
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.checkpoint_path}")
        
        # Setup providers based on device
        if self.device == 'cuda' and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            print("Using CUDA acceleration for ONNX")
        else:
            providers = ['CPUExecutionProvider']
            if self.device == 'cuda':
                print("CUDA requested but not available for ONNX, falling back to CPU")
        
        # Create inference session
        ort_session = ort.InferenceSession(str(self.checkpoint_path), providers=providers)
        
        print(f"Loaded ONNX model: {self.checkpoint_path}")
        print(f"ONNX providers: {ort_session.get_providers()}")
        
        return ort_session
    
    def _pytorch_inference(self, stft_input: torch.Tensor) -> torch.Tensor:
        """PyTorch model inference"""
        with torch.no_grad():
            output = self.model(stft_input)
        return output
    
    def _onnx_inference(self, stft_input: torch.Tensor) -> torch.Tensor:
        """ONNX model inference"""
        # Convert to numpy
        input_np = stft_input.cpu().numpy()
        
        # Run inference
        output_np = self.ort_session.run(None, {'input': input_np})[0]
        
        # Convert back to torch tensor
        output = torch.from_numpy(output_np)
        
        return output
    
    def _preprocess_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """Preprocess audio for inference"""
        # Convert to mono if needed
        if audio.dim() > 1 and audio.shape[0] > 1:
            audio = audio.mean(dim=0)
        elif audio.dim() > 1:
            audio = audio.squeeze(0)
        
        # Ensure audio is 1D
        if audio.dim() == 0:
            audio = audio.unsqueeze(0)
        
        return audio
    
    def _enhance_segment(self, audio_segment: torch.Tensor) -> torch.Tensor:
        """Enhance a single audio segment"""
        original_length = audio_segment.shape[0]
        
        # Move to device for PyTorch backend
        if self.backend == 'pytorch':
            audio_segment = audio_segment.to(self.device)
        
        # Convert to STFT domain
        if self.backend == 'pytorch':
            window = torch.hann_window(512).pow(0.5).to(self.device)
        else:
            window = torch.hann_window(512).pow(0.5)
        
        # Compute STFT
        stft_complex = torch.stft(
            audio_segment, 
            n_fft=512, 
            hop_length=256, 
            win_length=512, 
            window=window, 
            return_complex=True
        )
        
        # Convert to real/imaginary format for GTCRN model (F, T, 2)
        stft_real_imag = torch.stack([stft_complex.real, stft_complex.imag], dim=-1)
        
        # Add batch dimension: (1, F, T, 2)
        stft_batch = stft_real_imag.unsqueeze(0)
        
        # Model inference (backend-agnostic)
        enhanced_stft = self.model_inference(stft_batch)  # (1, F, T, 2)
        
        # Remove batch dimension and convert to complex
        enhanced_stft = enhanced_stft.squeeze(0)  # (F, T, 2)
        
        # Move back to CPU for ISTFT if needed
        if self.backend == 'pytorch' and enhanced_stft.device != window.device:
            enhanced_stft = enhanced_stft.to(window.device)
        
        enhanced_complex = torch.complex(enhanced_stft[..., 0], enhanced_stft[..., 1])
        
        # Convert back to time domain
        enhanced_audio = torch.istft(
            enhanced_complex,
            n_fft=512,
            hop_length=256,
            win_length=512,
            window=window
        )
        
        # Ensure output length matches input length
        if enhanced_audio.shape[0] != original_length:
            if enhanced_audio.shape[0] < original_length:
                # Pad if shorter
                padding = original_length - enhanced_audio.shape[0]
                enhanced_audio = torch.nn.functional.pad(enhanced_audio, (0, padding))
            else:
                # Trim if longer (more common)
                enhanced_audio = enhanced_audio[:original_length]
        
        return enhanced_audio.cpu()
    
    def enhance_audio(self, audio: torch.Tensor, overlap_ratio: float = 0.25) -> torch.Tensor:
        """
        Enhance audio with overlap-add for long sequences
        
        Args:
            audio: Input audio tensor (1D)
            overlap_ratio: Overlap ratio between segments (0.0 - 0.5)
        
        Returns:
            Enhanced audio tensor
        """
        # Parameters for segmentation
        segment_length = 16000  # 1 second at 16kHz
        hop_length = int(segment_length * (1 - overlap_ratio))
        
        # If audio is shorter than segment length, process directly
        if audio.shape[0] <= segment_length:
            enhanced = self._enhance_segment(audio)
            # Handle potential length mismatch
            if enhanced.shape[0] != audio.shape[0]:
                if enhanced.shape[0] < audio.shape[0]:
                    # If enhanced is shorter, pad it
                    padding = audio.shape[0] - enhanced.shape[0]
                    enhanced = torch.nn.functional.pad(enhanced, (0, padding))
                else:
                    # If enhanced is longer, trim it
                    enhanced = enhanced[:audio.shape[0]]
            return enhanced
        
        # Initialize output
        enhanced_audio = torch.zeros_like(audio)
        normalization_factor = torch.zeros_like(audio)
        
        # Process overlapping segments
        for start_idx in range(0, audio.shape[0] - segment_length + 1, hop_length):
            end_idx = start_idx + segment_length
            
            # Extract segment
            segment = audio[start_idx:end_idx]
            
            # Enhance segment
            enhanced_segment = self._enhance_segment(segment)
            
            # Handle length mismatch between enhanced segment and expected length
            actual_length = enhanced_segment.shape[0]
            expected_length = segment_length
            
            if actual_length != expected_length:
                if actual_length < expected_length:
                    # Pad if shorter
                    padding = expected_length - actual_length
                    enhanced_segment = torch.nn.functional.pad(enhanced_segment, (0, padding))
                else:
                    # Trim if longer
                    enhanced_segment = enhanced_segment[:expected_length]
            
            # Apply window for smooth overlap-add
            window = torch.hann_window(enhanced_segment.shape[0])
            enhanced_segment = enhanced_segment * window
            window_norm = window
            
            # Add to output with proper length handling
            output_end = min(start_idx + enhanced_segment.shape[0], enhanced_audio.shape[0])
            actual_seg_length = output_end - start_idx
            
            enhanced_audio[start_idx:output_end] += enhanced_segment[:actual_seg_length]
            normalization_factor[start_idx:output_end] += window_norm[:actual_seg_length]
        
        # Handle remaining audio (if any)
        if audio.shape[0] % hop_length != 0:
            start_idx = max(0, audio.shape[0] - segment_length)
            segment = audio[start_idx:]
            
            # Pad if necessary
            if segment.shape[0] < segment_length:
                padding = segment_length - segment.shape[0]
                segment = torch.nn.functional.pad(segment, (0, padding))
            
            enhanced_segment = self._enhance_segment(segment)
            
            # Handle length mismatch
            expected_length = audio.shape[0] - start_idx
            if enhanced_segment.shape[0] != segment_length:
                if enhanced_segment.shape[0] < segment_length:
                    padding = segment_length - enhanced_segment.shape[0]
                    enhanced_segment = torch.nn.functional.pad(enhanced_segment, (0, padding))
                else:
                    enhanced_segment = enhanced_segment[:segment_length]
            
            # Trim to actual remaining length
            enhanced_segment = enhanced_segment[:expected_length]
            
            # Apply window
            window_len = enhanced_segment.shape[0]
            if window_len > 0:
                window = torch.hann_window(window_len)
                enhanced_segment = enhanced_segment * window
                
                enhanced_audio[start_idx:start_idx + window_len] += enhanced_segment
                normalization_factor[start_idx:start_idx + window_len] += window
        
        # Normalize
        normalization_factor = torch.clamp(normalization_factor, min=1e-8)
        enhanced_audio = enhanced_audio / normalization_factor
        
        return enhanced_audio
    
    def benchmark_inference(self, audio_length: int = 16000, num_runs: int = 10):
        """Benchmark inference speed"""
        print(f"\nBenchmarking {self.backend.upper()} inference...")
        
        # Create dummy audio
        dummy_audio = torch.randn(audio_length)
        
        # Warmup
        for _ in range(3):
            _ = self._enhance_segment(dummy_audio)
        
        # Benchmark
        start_time = time.time()
        for _ in range(num_runs):
            _ = self._enhance_segment(dummy_audio)
        
        total_time = time.time() - start_time
        avg_time = total_time / num_runs
        
        print(f"Average inference time: {avg_time*1000:.2f}ms ({audio_length/self.sr:.2f}s audio)")
        print(f"Real-time factor: {(audio_length/self.sr)/avg_time:.2f}x")
        
        return avg_time
    
    def process_file(self, input_path: str, output_path: str = None, 
                    target_sr: int = None) -> str:
        """Process a single audio file (same as before)"""
        input_path = Path(input_path)
        
        if output_path is None:
            output_path = input_path.parent / f"{input_path.stem}_enhanced{input_path.suffix}"
        else:
            output_path = Path(output_path)
        
        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load audio
        try:
            audio, sr = torchaudio.load(input_path)
        except Exception as e:
            print(f"Error loading {input_path}: {e}")
            return None
        
        # Resample if needed
        if sr != self.sr:
            resampler = torchaudio.transforms.Resample(sr, self.sr)
            audio = resampler(audio)
            print(f"Resampled from {sr}Hz to {self.sr}Hz")
        
        # Preprocess
        audio = self._preprocess_audio(audio)
        original_length = audio.shape[0]
        
        # Enhance audio
        print(f"Processing {input_path.name} ({original_length/self.sr:.2f}s) using {self.backend.upper()}...")
        start_time = time.time()
        enhanced_audio = self.enhance_audio(audio)
        process_time = time.time() - start_time
        
        print(f"Processing completed in {process_time:.2f}s (RTF: {(original_length/self.sr)/process_time:.2f}x)")
        
        # Ensure output has same length as input
        if enhanced_audio.shape[0] != original_length:
            enhanced_audio = enhanced_audio[:original_length]
        
        # Resample back if needed
        output_sr = target_sr or sr
        if output_sr != self.sr:
            resampler = torchaudio.transforms.Resample(self.sr, output_sr)
            enhanced_audio = resampler(enhanced_audio.unsqueeze(0)).squeeze(0)
        
        # Save enhanced audio
        try:
            torchaudio.save(output_path, enhanced_audio.unsqueeze(0), output_sr)
            print(f"Saved enhanced audio to {output_path}")
            return str(output_path)
        except Exception as e:
            print(f"Error saving {output_path}: {e}")
            return None
    
    def process_directory(self, input_dir: str, output_dir: str = None, 
                         file_pattern: str = "*.wav", target_sr: int = None) -> list:
        """Process all audio files in a directory (same as before)"""
        input_dir = Path(input_dir)
        
        if output_dir is None:
            output_dir = input_dir / "enhanced"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all audio files
        audio_files = list(input_dir.glob(file_pattern))
        if not audio_files:
            print(f"No audio files found matching pattern '{file_pattern}' in {input_dir}")
            return []
        
        print(f"Found {len(audio_files)} audio files to process using {self.backend.upper()}")
        
        processed_files = []
        failed_files = []
        total_start_time = time.time()
        
        # Process each file
        for audio_file in tqdm(audio_files, desc="Processing audio files"):
            output_file = output_dir / f"{audio_file.stem}_enhanced{audio_file.suffix}"
            
            result = self.process_file(str(audio_file), str(output_file), target_sr)
            
            if result:
                processed_files.append(result)
            else:
                failed_files.append(str(audio_file))
        
        total_time = time.time() - total_start_time
        
        print(f"\nProcessing complete!")
        print(f"Total time: {total_time:.2f}s")
        print(f"Successfully processed: {len(processed_files)} files")
        if failed_files:
            print(f"Failed to process: {len(failed_files)} files")
            for failed_file in failed_files:
                print(f"  - {failed_file}")
        
        return processed_files


def main():
    parser = argparse.ArgumentParser(description="GTCRN Audio Enhancement Inference (PyTorch + ONNX)")
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained model checkpoint (.pth or .onnx)')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda'],
                       help='Device to run inference on')
    parser.add_argument('--backend', type=str, default='auto',
                       choices=['auto', 'pytorch', 'onnx'],
                       help='Backend to use for inference')
    
    # Input/Output arguments
    parser.add_argument('--input', type=str, required=True,
                       help='Input audio file or directory')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file or directory (optional)')
    parser.add_argument('--pattern', type=str, default='*.wav',
                       help='File pattern for directory processing')
    
    # Audio arguments
    parser.add_argument('--target_sr', type=int, default=None,
                       help='Target sample rate for output (keep original if not specified)')
    parser.add_argument('--overlap', type=float, default=0.25,
                       help='Overlap ratio for long audio processing (0.0-0.5)')
    
    # Benchmark arguments
    parser.add_argument('--benchmark', action='store_true',
                       help='Run inference speed benchmark')
    
    args = parser.parse_args()
    
    # Initialize inference
    try:
        inferencer = GTCRNInference(args.checkpoint, args.device, args.backend)
    except Exception as e:
        print(f"Error initializing model: {e}")
        return
    
    # Run benchmark if requested
    if args.benchmark:
        inferencer.benchmark_inference()
    
    input_path = Path(args.input)
    
    # Process single file or directory
    if input_path.is_file():
        # Process single file
        print(f"Processing single file: {input_path}")
        result = inferencer.process_file(
            str(input_path), 
            args.output, 
            args.target_sr
        )
    
    elif input_path.is_dir():
        # Process directory
        print(f"Processing directory: {input_path}")
        results = inferencer.process_directory(
            str(input_path),
            args.output,
            args.pattern,
            args.target_sr
        )
    
    else:
        print(f"Error: {input_path} is not a valid file or directory")


if __name__ == "__main__":
    main()