set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# 后台脚本不会自动加载终端里的 Conda 初始化，需要先加载再激活。
source /home/remote/miniconda3/etc/profile.d/conda.sh
conda activate pi_base
export CUDA_VISIBLE_DEVICES=3
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.99}"
exec python -u scripts/train.py pi05_lingx --exp_name factory_check_1130_2_1_joint "$@"
