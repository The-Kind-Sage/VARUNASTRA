# Running the notebook from Google Colab on your own GPU (Windows)

Colab can act as a front end to a Jupyter server on your laptop. The code, data and GPU are all
local; Colab only shows the notebook. Nothing is uploaded to Google.

## One-time setup

```powershell
D:\Flood\flood-env\Scripts\activate
pip install notebook          # Jupyter server (already present in flood-env)
```

## Every session

1. **Start Jupyter** in a PowerShell window and leave it open:

   ```powershell
   D:\Flood\flood-env\Scripts\activate
   cd D:\Flood\VARUNASTRA
   jupyter notebook --ServerApp.allow_origin="https://colab.research.google.com" --port=8888 --ServerApp.port_retries=0 --ServerApp.allow_credentials=True --no-browser
   ```

   It prints a URL like `http://localhost:8888/tree?token=abc123...`. Copy the one that starts with
   `http://localhost:8888/` and includes the token.

2. **In Colab**: open `flood_mapping_colab.ipynb` (File → Upload notebook, or from Drive/GitHub).
3. Top right: **Connect ▾ → Connect to a local runtime**, paste the tokenised URL, then **Connect**.
4. Run cell 1, then cell 3 (GPU check). It should show `NVIDIA GeForce RTX 5070 Laptop GPU` and `sm_120`.

The notebook runs in the `flood-env` interpreter that launched Jupyter. Paths like `D:\Flood\VARUNASTRA`
are paths on your laptop. `google.colab` (Drive mount, file upload widgets) does **not** work on a local runtime.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Colab: "Unable to connect to the runtime" | Server not running, wrong port/token, or missing CORS flag | Keep the PowerShell window open; restart Jupyter with the exact command above; paste the full URL **with** `?token=`. Use Chrome/Edge, and allow third-party cookies for colab.research.google.com if blocked. Port 8888 busy → pick another port in both places. |
| `torch.cuda.is_available()` is `False` | CPU-only torch, wrong kernel, or old driver | `python -c "import torch; print(torch.__version__)"` must end in `+cu128`. If not: `pip uninstall -y torch torchvision`, then `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`. Check `sys.executable` points into `D:\Flood\flood-env`. Update the NVIDIA driver. |
| `OSError: [WinError 4551] An Application Control policy has blocked this file` (c10_cuda.dll, rasterio `_warp`) | Windows **Smart App Control** checking unsigned DLLs | Often clears by itself after the first block, once the reputation check completes (it did on this machine). If it keeps blocking, the options are WSL2, or turning Smart App Control off (Windows Security → App & browser control). Note that it cannot be turned back on without resetting Windows. |
| `CUDA error: no kernel image is available for execution on the device` / `sm_120 is not compatible` | torch built without Blackwell kernels (cu118/cu121/cu124, or old version) | Reinstall from the **cu128** index (above). `torch.cuda.get_arch_list()` must include `sm_120`. |
| `CUDA out of memory` | 8 GB VRAM exceeded (larger encoder, bigger crops/batch) | Lower `train.batch_size` (16 → 8), keep `amp: true`, keep `crop_size: 256`; for predict use `--batch_size 2`. Close other GPU apps (games, browsers with HW accel). |
| System RAM fills up / PC freezes | `num_workers > 0` on Windows copies the in-RAM chip cache into every worker process | Keep `data.num_workers: 0` (the cache makes loading fast anyway). Restart the kernel between runs to free memory. |
