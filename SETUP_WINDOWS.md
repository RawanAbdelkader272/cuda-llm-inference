# Setting up the RTX 3060 laptop (Windows, WSL2)

The engine is built and run inside WSL2 (Ubuntu on Windows). Windows provides the GPU driver, and Ubuntu provides the compilers, CUDA toolkit and Python. The versions below were checked on 2026-12-11. PyTorch 2.15 is built with CUDA 13.2, so the toolkit is 13.2 too, because PyTorch's extension builder needs the same major version and a matching minor version avoids warnings.

You need about 20 GB free on C: and the charger plugged in.

## A. Windows (once)

1. Use Windows 11, or Windows 10 version 21H2 or later (run `winver` to check).
2. Install the latest NVIDIA driver for the RTX 3060 Laptop GPU from https://www.nvidia.com/drivers/ (Game Ready or Studio). This is the only NVIDIA driver to install. Never install one inside Ubuntu.
3. Open the GPU performance counters for Nsight Compute. In the NVIDIA Control Panel, open the Desktop menu, tick Enable Developer Settings, then go to Developer, Manage GPU Performance Counters, and choose "Allow access to the GPU performance counters to all users".
4. Install WSL with Ubuntu 24.04. In PowerShell opened as Administrator:
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
   Restart when asked. Ubuntu then asks for a Linux user name and password, separate from your Windows login. You will need that password for `sudo`. Then, in PowerShell:
   ```powershell
   wsl --update
   wsl -l -v        # Ubuntu-24.04 must show VERSION 2
   ```
5. Install VS Code and its "WSL" extension (by Microsoft). The "Nsight Visual Studio Code Edition" extension adds CUDA highlighting and debugging, but it is optional.

## B. Ubuntu (open "Ubuntu 24.04" from the Start menu)

6. Check that the GPU is visible. It should list the NVIDIA GeForce RTX 3060 Laptop GPU. Some fields, such as GPU utilization, show N/A in WSL, which is normal.
   ```bash
   nvidia-smi
   ```
7. Base packages:
   ```bash
   sudo apt update && sudo apt upgrade -y
   sudo apt install -y build-essential git python3-dev python3-venv unzip
   ```
8. CUDA toolkit 13.2 from NVIDIA's Ubuntu 24.04 repository. NVIDIA has deprecated its separate WSL repository, so use this one. Install `cuda-toolkit-13-2` only, never `cuda` or `cuda-drivers`, which would try to install a Linux driver.
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt update
   sudo apt install -y cuda-toolkit-13-2
   echo 'export CUDA_HOME=/usr/local/cuda-13.2' >> ~/.bashrc
   echo 'export PATH=$CUDA_HOME/bin:$PATH' >> ~/.bashrc
   source ~/.bashrc
   nvcc --version                       # release 13.2
   which compute-sanitizer ncu          # both should be found
   ```
9. Python environment with PyTorch:
   ```bash
   python3 -m venv ~/venvs/llm
   echo 'source ~/venvs/llm/bin/activate' >> ~/.bashrc
   source ~/venvs/llm/bin/activate
   pip install --upgrade pip
   pip install torch --index-url https://download.pytorch.org/whl/cu132
   python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   Expected: `2.15.0+cu132 13.2 True NVIDIA GeForce RTX 3060 Laptop GPU`.
10. Get the code into the Linux home folder. Keep it out of `/mnt/c/...`, because building from the Windows drive is much slower.
    - From GitHub:
      ```bash
      git clone https://github.com/RawanAbdelkader272/cuda-llm-inference.git ~/llm_engine
      git config --global user.name "Rawan Abdelkader"
      git config --global user.email "<the email on your GitHub commits>"
      ```
    - Or from a zip copied to Downloads:
      ```bash
      unzip /mnt/c/Users/<your Windows user>/Downloads/llm_engine.zip -d ~/
      ```
11. Install the project's packages, build, and run every test:
    ```bash
    cd ~/llm_engine
    pip install -r requirements.txt
    python -m engine.ops_cuda            # first build, about a minute
    python -m pytest                     # 17 reference + 28 kernel + 1 engine test
    python -m engine.generate --model HuggingFaceTB/SmolLM2-135M --max-new 48 --compare-hf
    ```
    Then follow "Checking a kernel" in README.md for the sanitizer runs and for adding ops to `DONE`.
12. Open the project in VS Code with `code ~/llm_engine`. The first time, VS Code installs its server inside WSL.

## C. Claude Code on the laptop (optional)

With Claude Code running in WSL, the kernels can be built, tested and profiled in the same session that edits them.

```bash
curl -fsSL https://claude.ai/install.sh | bash
cd ~/llm_engine && claude
```

## Later

- Llama 3.2 1B is gated. Accept the license on its Hugging Face page, create a read token, and run `hf auth login` inside the venv.
- For timing runs, plug in the charger and choose the best-performance power mode, in Windows and in the laptop maker's control app. Laptop clocks change with power and heat.
- If a build gets killed for lack of memory, give WSL more RAM. Create `C:\Users\<you>\.wslconfig` containing `[wsl2]` and, on the next line, `memory=12GB`, then run `wsl --shutdown` in PowerShell.
- The laptop 3060 has 6 GB. Llama 3.2 1B in FP16 (about 2.5 GB) fits, but running it next to a second full copy for comparison is tight.
