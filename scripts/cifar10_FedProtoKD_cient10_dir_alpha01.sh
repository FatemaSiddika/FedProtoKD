#!/bin/bash

#SBATCH --account=lab_account
#SBATCH --time=00-18:0:00  
#SBATCH --nodes=1  
#SBATCH --ntasks-per-node=6  
#SBATCH --mem=128G   
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=xyz
#SBATCH --job-name=c100_a01

#SBATCH --output="/FedProtoKD/data/ccgrid26/slurm_system_log_%j.txt"
#SBATCH --error="/FedProtoKD/data/ccgrid26/slurm_system_err_%j.txt"

TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)
LOG_DIR="/FedProtoKD/data/ccgrid26"

MY_OUTPUT="${LOG_DIR}/cifar100_alpha_01_hetero_RMGnet_${TIMESTAMP}.txt"
MY_ERROR="${LOG_DIR}/cifar100_alpha_01_hetero_RMGnet_${TIMESTAMP}.err"

echo "Redirecting output to: ${MY_OUTPUT}"
exec > "${MY_OUTPUT}" 2> "${MY_ERROR}"

source myenv/bin/activate
cd /FedProtoKD/

python -u exps/FedProtoKD.py \
  --alpha 0.1 \
  --dataset 'cifar100' \
  --num_classes 100 \
  --num_users 10 \
  --FedTGP 0 \
  --rounds 100 \
  --proto_comn_dim 512 \
  --is_apply_ce_adjust_weight 1 \
  --local_learnable_layer 1 \
  --class_wise_margin 1 \
  --CE_adjust_clients_KD 1 \
  --compute_hard_contrastive_loss 0 \
  --local_train_ep 5 \
  --global_epochs 10 \
  --IsHomogeneousModel 0 