# VARUNASTRA: use Google Colab with your own laptop GPU (local runtime)

The notebook opens in Colab in your browser, but every cell runs on your laptop (RTX 5070, 32 GB RAM).
Data, checkpoints and outputs are saved on your own disk.

## One-time setup (Windows)

1. **Update the NVIDIA driver** (GeForce Experience / NVIDIA App, or nvidia.com/drivers).
2. **Install Python 3.12** from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
3. **Unzip `VARUNASTRA.zip`** to your user folder so you get `C:\Users\<you>\VARUNASTRA\src\...`
4. **Create an environment and install Jupyter.** Open *Command Prompt*:
   ```bat
   py -3.12 -m venv %USERPROFILE%\flood-env
   %USERPROFILE%\flood-env\Scripts\activate
   python -m pip install --upgrade pip notebook
   ```

## Every time you work

1. Plug in the laptop and set Armoury Crate to **Performance / Turbo**.
2. Start Jupyter so that Colab is allowed to connect (one line, Command Prompt):
   ```bat
   %USERPROFILE%\flood-env\Scripts\activate
   cd %USERPROFILE%\VARUNASTRA
   jupyter notebook --ServerApp.allow_origin="https://colab.research.google.com" --port=8888 --ServerApp.port_retries=0 --ServerApp.allow_credentials=True --no-browser
   ```
   If you have an old Jupyter Notebook (version 6 or earlier), write `NotebookApp` instead of `ServerApp` in the flags.
3. Copy the URL it prints, which looks like `http://localhost:8888/tree?token=abc123...`.
4. In Colab (https://colab.research.google.com): **File → Upload notebook →** `flood_mapping_colab.ipynb`.
5. Top right: **Connect ▾ → Connect to a local runtime**. Paste the URL, then click **Connect**.
   It should say "Connected (Local)".
6. Run the notebook cells top to bottom. Cell 3 should print your RTX 5070.

## Good to know

- Leave the Command Prompt window open while working. Closing it disconnects Colab.
- The laptop must stay awake. Set Windows power/sleep to "Never" while plugged in.
- `google.colab` features (Drive mount, `files.upload`) don't work on a local runtime. They aren't needed because your files are already on your disk.
- If the browser tab closes during training, training keeps running in Jupyter. The best checkpoint is still saved to `runs/.../best.pt`, but you lose the live output in that cell.
- When teammates open your shared notebook, it runs on Colab's own servers, not your laptop. Each person connects to their own local runtime.
- Security: a local runtime can read and write files on your computer, so only run notebooks you trust.

## Troubleshooting

| Problem | Fix |
|---|---|
| Colab "Unable to connect" | Check that Jupyter was started with the `allow_origin` flag and that you pasted the full URL including `?token=`. Try `http://127.0.0.1:8888/?token=...` |
| `torch.cuda.is_available()` is False | Re-run cell 2 (installs the CUDA 12.8 PyTorch build) and update the NVIDIA driver |
| `no kernel image is available` / `sm_120` error | Your PyTorch is too old for RTX 50-series. Install the cu128 build from cell 2 |
| CUDA out of memory | Lower `batch_size` to 8 in `configs/sen1floods11.yaml` |
| RAM fills up | Keep `num_workers: 0` |
