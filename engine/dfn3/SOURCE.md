# DeepFilterNet3 streaming code

These files come from the `mlx-audio` project, MIT license (see `LICENSE`).

- Repository: https://github.com/Blaizzy/mlx-audio
- Commit: 602f00a469c025b8f48d6d95565f593aa49e12b6
- Path: `mlx_audio/sts/models/deepfilternet/`
- Files: `config.py`, `model.py`, `network.py`, `network_df1.py`, `streaming.py`, `weight_loader.py`

Changes for ClearMic Studio, each marked in the code:

- `model.py`: the imports of `mlx_audio` and `huggingface_hub` are optional.
- `model.py`: the loader does not print to stdout.

`__init__.py` is new. It finds the weights and gives the stream that the engine uses.

## Weights

- Model: DeepFilterNet3 by Hendrik Schröter, https://github.com/Rikorose/DeepFilterNet (MIT or Apache-2.0)
- MLX conversion: https://huggingface.co/mlx-community/DeepFilterNet-mlx (MIT), folder `v3`
- Revision: 220d5dfb7266352272d74c2a7d2025c59e07b391
- sha256 of `v3/model.safetensors`: fca0af2f25cad49d74fc9ac5f9155813416e4b350ec344bb433b4a48a9a76d38
- sha256 of `v3/config.json`: cc96fe1bf688e99ed9d31c26ad881d8e0799394862eb35e0be2513afcb3cf7ca

The engine checks both sha256 values before it loads the files.
