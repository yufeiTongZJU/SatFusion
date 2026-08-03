import os
import subprocess
import sys
from pathlib import Path

# Resolve paths relative to this file so the script works from any directory.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(
    os.environ.get("WORLDSTRAT_ROOT", PROJECT_DIR.parent / "dataset_entire")
).expanduser().resolve()

# 基础命令
default_train_command = [
    sys.executable, str(PROJECT_DIR / "train.py"),
    "--accelerator", "gpu",
    "--devices", "1",
    "--precision", "16",
    "--seed", "122938034",
    "--data_split_seed", "386564310",
    "--batch_size", "8" ,
    "--num_workers", "8",
    "--max_epochs", "20",

    # Model/Hyperparameters
    "--model", "ourframework",
    "--hidden_channels", "128",
    "--zoom_factor", "2",
    "--shift_px", "2",
    "--shift_mode", "lanczos",
    "--shift_step", "0.5",
    "--learning_rate", "1e-4",
    "--use_reference_frame",

    # Data
    "--dataset", "JIF",
    "--root", str(DATA_ROOT),
    "--input_size", "160", "160",
    "--output_size", "500", "500",
    "--chip_size", "50", "50",
    "--lr_bands_to_use", "true_color",
    "--revisits", "8",

    # loss
    "--w_mse", "0.3",
    "--w_mae", "0.3",
    "--w_ssim", "0.2",
    "--w_sam", "0.2",

    # Training, validation, test splits
    "--list_of_aois", str(PROJECT_DIR / "pretrained_model" / "final_split.csv"),
]

''' 
    ----------------------------------Readme---------------------------------------------------------------------------------------
        To test with a simulated dataset, please add the parameter: 
        + ["--use_artificial_dataset"]
    ----------------------------------Readme---------------------------------------------------------------------------------------

'''

runs = [
    # “--ourMISRmodel” corresponds to MFIF_Fusion in Satfusion, and “--ourSharpeningmodel” corresponds to MSIF_Fusion in Satfusion.
    # do not set below params both None
    # ourMISRmodel other choice: None, SRCNN, HighResNet, RAMS, TRNet, TRNet_pan(TRNet_pan is Satfusion* here),
    # ourSharpeningmodel other choice: None, PNN, PANNet, U2Net, Pan_Mamba, ARConv,

    default_train_command + ["--ourMISRmodel", "SRCNN", "--ourSharpeningmodel", "Pan_Mamba"],

]




# 顺序执行
for i, run in enumerate(runs):
    print(f"\n========== Running experiment {i} ==========\n")
    subprocess.run(run, check=True, cwd=PROJECT_DIR)
