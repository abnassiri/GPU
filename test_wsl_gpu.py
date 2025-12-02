#!/usr/bin/env python3
"""
Test GPU dans WSL2 avec NVIDIA RTX 3050
"""

import torch
import subprocess
import os

print("="*60)
print("TEST CONFIGURATION GPU WSL2")
print("="*60)

# 1. Vérifier si on est en WSL
with open('/proc/version', 'r') as f:
    content = f.read()
    if 'WSL' in content or 'Microsoft' in content:
        print("✅ Environnement: WSL détecté")
    else:
        print("⚠️  Attention: Pas en WSL?")

# 2. Vérifier accès GPU NVIDIA
try:
    result = subprocess.run(['nvidia-smi'], 
                          capture_output=True, 
                          text=True, 
                          shell=True)
    
    if result.returncode == 0:
        print("✅ NVIDIA GPU accessible depuis WSL")
        print("\nNVIDIA-SMI Output:")
        print("-"*40)
        # Afficher les premières lignes
        lines = result.stdout.split('\n')
        for i, line in enumerate(lines[:8]):
            print(f"{line}")
        print("-"*40)
        
        # Extraire le nom du GPU
        for line in lines:
            if "3050" in line:
                print(f"\n🎯 GPU identifié: {line.strip()}")
                break
    else:
        print("❌ nvidia-smi échoué")
        print(f"Erreur: {result.stderr}")
        
except FileNotFoundError:
    print("❌ nvidia-smi non installé dans WSL")
    print("Installez: sudo apt install nvidia-utils-510-server")

# 3. Test PyTorch CUDA
print("\n" + "="*60)
print("TEST PYTORCH CUDA")
print("="*60)

if torch.cuda.is_available():
    print(f"✅ PyTorch voit CUDA!")
    print(f"   Nom GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Mémoire: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"   CUDA Version: {torch.version.cuda}")
    
    # Test simple
    x = torch.tensor([1.0, 2.0, 3.0]).cuda()
    print(f"✅ Tensor sur GPU: {x.is_cuda}")
    
    # Benchmark
    import time
    size = 5000
    a_cpu = torch.randn(size, size)
    b_cpu = torch.randn(size, size)
    
    # CPU
    start = time.time()
    c_cpu = torch.mm(a_cpu, b_cpu)
    cpu_time = time.time() - start
    
    # GPU
    a_gpu = a_cpu.cuda()
    b_gpu = b_cpu.cuda()
    start = time.time()
    c_gpu = torch.mm(a_gpu, b_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    
    print(f"\n⏱️  Benchmark MatMul {size}x{size}:")
    print(f"   CPU: {cpu_time:.3f}s")
    print(f"   GPU: {gpu_time:.3f}s")
    print(f"   🚀 Accélération: {cpu_time/gpu_time:.1f}x")
    
else:
    print("❌ PyTorch ne voit pas CUDA")
    print("\nDiagnostic:")
    print("1. Vérifiez driver NVIDIA WSL sur Windows")
    print("2. Redémarrez WSL: wsl --shutdown")
    print("3. Vérifiez CUDA dans WSL: nvcc --version")

# 4. Vérifier variables d'environnement
print("\n" + "="*60)
print("VARIABLES D'ENVIRONNEMENT")
print("="*60)
env_vars = ['CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'PATH']
for var in env_vars:
    value = os.environ.get(var, 'Non défini')
    print(f"{var}: {value[:100]}{'...' if len(value) > 100 else ''}")

print("\n" + "="*60)
print("CONFIGURATION RECOMMANDÉE TERMINÉE")
print("="*60)