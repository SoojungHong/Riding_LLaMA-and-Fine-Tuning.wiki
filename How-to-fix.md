### Error 1 : 
AssertionError: Torch not compiled with CUDA enabled

### Solution 1 : 
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
Install pytorch via https://pytorch.org/


### Error 2 : 
torch.cuda.is_available() false

### Solution 2 : 
Your graphics card does not support CUDA 9.0.

https://stackoverflow.com/questions/60987997/why-torch-cuda-is-available-returns-false-even-after-installing-pytorch-with


Error :
No CUDA runtime is found, using CUDA_HOME='/usr'