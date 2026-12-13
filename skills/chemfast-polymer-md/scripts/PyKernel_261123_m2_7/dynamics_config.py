"""All file names and analysis settings are collected here. Paths are relative to pi2."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METADATA_FILE = ROOT / '1100pi_data.pkl'
OUTPUT_ROOT = ROOT / 'Analysis_m26'
RUN_SUBDIR = Path('Run_Data/Run')

# To analyze anneal: change SOURCE_STAGE, topology/GRO and TRAJECTORIES together.
SOURCE_STAGE = 'small'
TOPOLOGY_FILE = 'small_ini.tpr'
MAPPING_GRO_FILE = 'small_ini.gro'
TRAJECTORIES = {
    800:  ('small_800_uw.xtc', 100.0, 1000.0),
    900:  ('small_900_uw.xtc', 2100.0, 3000.0),
    1000: ('small_1000_uw.xtc', 4100.0, 5000.0),
}
TRAJECTORY_ALREADY_UNWRAPPED = True
Q_VALUES = np.arange(5.0,12.0)
OUTPUT_LAGS_PS = np.linspace(0,500,501)
CIJ_LAGS_PS = np.array([0.1,1.0,10.0,100.0,200.0])
CIJ_ORIGIN_STRIDE_PS = 1.0
MIN_ORIGINS = 20
TRIM_ENDS = 0  # original mapping convention; no additional end-unit exclusion
FFT_WORKERS = 40
THREADS_PER_WORKER = 1
OVERWRITE = False  # Set True only when recalculating saved trimer results
USE_CUDA = True          # True: use PyTorch CUDA if available (falls back to CPU if unavailable)
CUDA_DEVICE = 'cuda:0'   # Target GPU device, e.g. 'cuda:0' or 'cuda:1'
CUDA_ATOM_CHUNK = 128    # Heavy atoms per GPU batch (~0.6 GB peak VRAM with CUDA_Q_CHUNK=64)
CUDA_Q_CHUNK = 64        # q-vectors per GPU matmul micro-batch
