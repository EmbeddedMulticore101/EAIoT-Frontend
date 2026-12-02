import subprocess
import re

results = []

def execute_pipeline(cmd, tag, dataset, bits):
    print(f"Running scenario: {tag} for {dataset}...")
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    stdout, _ = proc.communicate()
    output = stdout.decode('utf-8')

    match = re.search(r"(?:Accuracy|Test accuracy|accuracy):\s*([\d.]+)%", output, re.IGNORECASE)
    acc = float(match.group(1)) if match else "Error"
    results.append({"Dataset": dataset, "Configuration": tag, "Bits (W/A)": bits, "Accuracy": f"{acc}%"})
    print(f"-> Accuracy: {acc}%\n")

print("--- Evaluating Baselines (FP32) ---")
subprocess.run("python main.py --model-file models/mnist_mlp.py --dataset-file datasets/mnist.py --train true --epochs 5 --output-dir build", shell=True)
subprocess.run("python main.py --model-file models/resnet20.py --dataset-file datasets/cifar10.py --train true --epochs 10 --output-dir build", shell=True)

execute_pipeline("python main.py --model-file models/mnist_mlp.py --dataset-file datasets/mnist.py --train false --weights-path build/mnist_mlp.pt", "FP32 Baseline", "MNIST", "32/32")
execute_pipeline("python main.py --model-file models/resnet20.py --dataset-file datasets/cifar10.py --train false --weights-path build/resnet20.pt", "FP32 Baseline", "CIFAR10", "32/32")

print("--- Running MNIST MLP Experiments ---")
execute_pipeline(
    "python main.py --model-file models/mnist_mlp.py --dataset-file datasets/mnist.py --train false --weights-path build/mnist_mlp.pt --calib-quant true --calib-weight-bits 8 --calib-activation-bits 8 --num-calibration-batches 10",
    "Calib Quant 8-bit", "MNIST", "8/8"
)

print("--- Running CIFAR10 CNN Experiments ---")
execute_pipeline(
    "python main.py --model-file models/resnet20.py --dataset-file datasets/cifar10.py --train false --weights-path build/resnet20.pt --calib-quant true --calib-weight-bits 8 --calib-activation-bits 8 --num-calibration-batches 10",
    "Calib Quant 8-bit", "CIFAR10", "8/8"
)

print("\n" + "="*70)
print(f"{'Dataset':<10} | {'Configuration':<25} | {'Bits (W/A)':<10} | {'Accuracy':<10}")
print("="*70)
for r in results:
    print(f"{r['Dataset']:<10} | {r['Configuration']:<25} | {r['Bits (W/A)']:<10} | {r['Accuracy']:<10}")
print("="*70)
