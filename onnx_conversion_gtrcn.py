import torch
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
import argparse
from pathlib import Path
import time

# Import your GTCRN model
try:
    from gtcrn_model import GTCRN
except ImportError:
    print("Error: Could not import GTCRN model. Make sure gtcrn_model.py is in the same directory.")
    exit(1)


def load_pytorch_model(checkpoint_path: str, device: str = 'cpu'):
    """Load PyTorch model from checkpoint"""
    print(f"Loading PyTorch model from {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize model
    model = GTCRN()
    
    # Load state dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded model state dict")
    
    model.eval()
    return model


def convert_to_onnx(model, onnx_path: str, input_shape: tuple = (1, 257, 63, 2)):
    """Convert PyTorch model to ONNX format"""
    print(f"Converting model to ONNX format...")
    print(f"Input shape: {input_shape}")
    
    # Create dummy input
    dummy_input = torch.randn(input_shape)
    
    # Export to ONNX
    torch.onnx.export(
        model,                          # model being run
        dummy_input,                    # model input (or a tuple for multiple inputs)
        onnx_path,                      # where to save the model
        export_params=True,             # store the trained parameter weights inside the model file
        opset_version=11,               # the ONNX version to export the model to
        do_constant_folding=True,       # whether to execute constant folding for optimization
        input_names=['input'],          # the model's input names
        output_names=['output'],        # the model's output names
        dynamic_axes={
            'input': {2: 'time_steps'},  # variable length time dimension
            'output': {2: 'time_steps'}  # variable length time dimension
        }
    )
    
    print(f"Model successfully exported to {onnx_path}")


def verify_onnx_model(onnx_path: str):
    """Verify the ONNX model is valid"""
    print("Verifying ONNX model...")
    
    # Load and check ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    
    print("ONNX model verification passed!")
    
    # Print model info
    print(f"Model inputs: {[input.name for input in onnx_model.graph.input]}")
    print(f"Model outputs: {[output.name for output in onnx_model.graph.output]}")


def benchmark_models(pytorch_model, onnx_path: str, input_shape: tuple = (1, 257, 63, 2), num_runs: int = 100):
    """Benchmark PyTorch vs ONNX inference speed"""
    print(f"\nBenchmarking models with {num_runs} runs...")
    
    # Create test input
    test_input = torch.randn(input_shape)
    print(test_input)
    # Benchmark PyTorch model
    pytorch_model.eval()
    with torch.no_grad():
        # Warmup
        for _ in range(10):
            print(_)
            _ = pytorch_model(test_input)
        
        # Benchmark
        start_time = time.time()
        for _ in range(num_runs):
            print(_)
            pytorch_output = pytorch_model(test_input)
            print(time.time())
        pytorch_time = time.time() - start_time
    
    # Benchmark ONNX model
    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    onnx_input = test_input.numpy()
    
    # Warmup
    for _ in range(10):
        print(_)
        _ = ort_session.run(None, {'input': onnx_input})
    
    # Benchmark
    start_time = time.time()
    for _ in range(num_runs):
        print("yes")
        onnx_output = ort_session.run(None, {'input': onnx_input})
        print(time.time())
    onnx_time = time.time() - start_time
    print(onnx_time)
    
    # Compare outputs
    output_diff = np.abs(pytorch_output.numpy() - onnx_output[0]).max()
    
    # Print results
    print(f"\nBenchmark Results ({num_runs} runs):")
    print(f"PyTorch inference time: {pytorch_time:.4f}s ({pytorch_time/num_runs*1000:.2f}ms per run)")
    print(f"ONNX inference time: {onnx_time:.4f}s ({onnx_time/num_runs*1000:.2f}ms per run)")
    print(f"Speedup: {pytorch_time/onnx_time:.2f}x")
    print(f"Max output difference: {output_diff:.2e}")
    
    if output_diff < 1e-5:
        print("✅ Outputs match within tolerance!")
    else:
        print("⚠️ Outputs differ significantly!")


def test_different_input_sizes(onnx_path: str):
    """Test ONNX model with different input sizes"""
    print("\nTesting ONNX model with different input sizes...")
    
    ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    
    # Test different time dimensions
    test_sizes = [31, 63, 127, 255]  # Different time steps
    
    for time_steps in test_sizes:
        input_shape = (1, 257, time_steps, 2)
        test_input = np.random.randn(*input_shape).astype(np.float32)
        
        try:
            start_time = time.time()
            output = ort_session.run(None, {'input': test_input})
            inference_time = time.time() - start_time
            
            print(f"Input shape {input_shape}: ✅ Success ({inference_time*1000:.2f}ms)")
            print(f"  Output shape: {output[0].shape}")
        except Exception as e:
            print(f"Input shape {input_shape}: ❌ Failed - {e}")


def optimize_onnx_model(input_onnx_path: str, output_onnx_path: str):
    """Optimize ONNX model for better performance"""
    try:
        import onnxoptimizer
        
        print("Optimizing ONNX model...")
        
        # Load model
        model = onnx.load(input_onnx_path)
        
        # Apply optimizations
        optimized_model = onnxoptimizer.optimize(model)
        
        # Save optimized model
        onnx.save(optimized_model, output_onnx_path)
        
        print(f"Optimized model saved to {output_onnx_path}")
        
        # Compare file sizes
        original_size = Path(input_onnx_path).stat().st_size
        optimized_size = Path(output_onnx_path).stat().st_size
        
        print(f"Original size: {original_size/1024/1024:.2f} MB")
        print(f"Optimized size: {optimized_size/1024/1024:.2f} MB")
        print(f"Size reduction: {(1 - optimized_size/original_size)*100:.1f}%")
        
    except ImportError:
        print("onnxoptimizer not installed. Install with: pip install onnxoptimizer")
        print("Skipping optimization step.")


def main():
    parser = argparse.ArgumentParser(description="Convert GTCRN PyTorch model to ONNX")
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to PyTorch checkpoint (.pth file)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output ONNX model path (default: same name as checkpoint with .onnx extension)')
    parser.add_argument('--input_shape', type=str, default='1,257,63,2',
                       help='Input shape as comma-separated values (default: 1,257,63,2)')
    parser.add_argument('--benchmark', action='store_true',
                       help='Run benchmark comparison between PyTorch and ONNX')
    parser.add_argument('--num_runs', type=int, default=100,
                       help='Number of runs for benchmark (default: 100)')
    parser.add_argument('--optimize', action='store_true',
                       help='Create optimized version of ONNX model')
    parser.add_argument('--test_sizes', action='store_true',
                       help='Test ONNX model with different input sizes')
    
    args = parser.parse_args()
    
    # Parse input shape
    input_shape = tuple(map(int, args.input_shape.split(',')))
    print(f"Using input shape: {input_shape}")
    
    # Set output path
    if args.output is None:
        checkpoint_path = Path(args.checkpoint)
        output_path = checkpoint_path.parent / f"{checkpoint_path.stem}.onnx"
    else:
        output_path = Path(args.output)
    
    # Load PyTorch model
    pytorch_model = load_pytorch_model(args.checkpoint)
    
    # Convert to ONNX
    convert_to_onnx(pytorch_model, str(output_path), input_shape)
    
    # Verify ONNX model
    verify_onnx_model(str(output_path))
    
    # Test with different input sizes
    if args.test_sizes:
        test_different_input_sizes(str(output_path))
    
    # Benchmark if requested
    if args.benchmark:
        benchmark_models(pytorch_model, str(output_path), input_shape, args.num_runs)
    
    # Optimize if requested
    if args.optimize:
        optimized_path = output_path.parent / f"{output_path.stem}_optimized.onnx"
        optimize_onnx_model(str(output_path), str(optimized_path))
    
    print(f"\n✅ Conversion complete! ONNX model saved at: {output_path}")
    
    # Print usage instructions
    print("\n📋 Usage Instructions:")
    print("1. Install ONNX Runtime: pip install onnxruntime")
    print("2. For GPU acceleration: pip install onnxruntime-gpu")
    print(f"3. Use the ONNX model in inference: --checkpoint {output_path} --backend onnx")


if __name__ == "__main__":
    main()