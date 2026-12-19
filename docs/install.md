# Installation

The code builds on [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) 1.2, as MSSF
does. It was tested with:

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 |
| GPU | NVIDIA RTX 3090 (24 GB) |
| Python | 3.9 |
| setuptools | 80.9.0 |
| PyTorch | 2.1.0 with CUDA 12.1 (pip wheels, no system CUDA toolkit) |
| mmengine / mmcv / mmdet | 0.10.7 / 2.1.0 / 3.3.0 |
| spconv / cumm | spconv-cu121 2.3.8 / cumm-cu121 0.7.11 |

```bash
conda create -n dopfusion python=3.9 -y
conda activate dopfusion

pip install setuptools==80.9.0
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install mmengine==0.10.7 mmdet==3.3.0
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install spconv-cu121==2.3.8 cumm-cu121==0.7.11
pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
pip install numpy==1.24.4 numba==0.57.1 scikit-learn==1.6.1 scikit-image==0.24.0 \
    nuscenes-devkit==1.2.0 lyft-dataset-sdk==0.0.8 open3d==0.19.0 shapely==2.0.7 \
    pyquaternion==0.9.9 terminaltables==3.1.10 prettytable==3.16.0 trimesh==4.11.5 \
    pandas==2.3.3 networkx==3.2.1 thop==0.1.1.post2209072238

git clone https://github.com/jsmin1128/dopfusion.git
cd dopfusion
pip install -v --no-build-isolation --config-settings editable_mode=compat -e .
```

The last command installs the repository as the `mmdet3d` package, which contains the MSSF and
DopFusion models. `--no-build-isolation` builds it with the PyTorch installed above, and
`editable_mode=compat` also puts the repository root on the Python path, which
`tools/create_data.py` needs. Check the installation with:

```bash
python -c "import mmdet3d, mmcv, mmdet; print(mmdet3d.__file__, mmcv.__version__, mmdet.__version__)"
```

The printed `mmdet3d` path should point into this repository. `environment.yaml` in the
repository root comes from MSSF (PyTorch 1.10, CUDA 11.3) and is not used here.
