
#### Error while running the model locally 
 
Once the model/s you want have been downloaded, you can run the model locally using the command below

<pre>(conda_env) <font color="#8AE234"><b>soojung@soojung-X299-UD4</b></font>:<font color="#729FCF"><b>~/llama</b></font>$ torchrun --nproc_per_node 1 example_text_completion.py --ckpt_dir /home/soojung/llama-2-7b --tokenizer_path /home/soojung/tokenizer.model --max_seq_len 128 --max_batch_size 4</pre>

The Error message is following. 
```
torch.cuda.OutOfMemoryError: CUDA out of memory. 
Tried to allocate 32.00 MiB (GPU 0; 11.91 GiB total capacity; 11.40 GiB already allocated; 7.56 MiB free; 11.41 GiB reserved in total by PyTorch) 

If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.  
See documentation for Memory Management and PYTORCH_CUDA_ALLOC_CONF

ERROR:torch.distributed.elastic.multiprocessing.api:failed (exitcode: 1) local_rank: 0 (pid: 3724) of binary: /home/soojung/anaconda3/envs/conda_env/bin/python
```


#### Error : ValueError: Converting into 4-bit or 8-bit weights from tf/flax weights is currently not supported, please make sure the weights are in PyTorch format.
