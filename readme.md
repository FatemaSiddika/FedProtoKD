# FedProtoKD: Dual-Distilled Heterogeneous Federated Learning with Adaptive Margins

This repository contains the implementation of **FedProtoKD**, proposed in:

**Fatema Siddika, Md Anwar Hossen, Wensheng Zhang, Anuj Sharma, Juan Pablo Muñoz, and Ali Jannesari**
*Dual-Distilled Heterogeneous Federated Learning with Adaptive Margins for Trainable Global Prototypes*
Accepted at **The IEEE International Symposium on Cluster, Cloud, and Internet Computing (CCGrid) 2026**.

Paper: https://arxiv.org/abs/2508.19009

## Overview

FedProtoKD is a heterogeneous federated learning framework that combines:

* Prototype-based knowledge transfer
* Dual knowledge distillation
* Adaptive margin learning
* Trainable global prototypes

The method improves collaboration among heterogeneous client models while addressing prototype margin shrinking and knowledge inconsistency issues.

## Supported Datasets

* CIFAR-10
* CIFAR-100
* Tiny-ImageNet

## Example Training Command

```bash
python -u exps/FedProtoKD.py \
  --alpha 0.1 \
  --dataset cifar100 \
  --num_classes 100 \
  --num_users 10 \
  --rounds 100 \
  --local_train_ep 5 \
  --global_epochs 10 \
  --proto_comn_dim 512 \
  --FedTGP 0 \
  --IsHomogeneousModel 0
```

## SLURM Execution

```bash
sbatch run_fedprotokd.sh
```

The provided SLURM script launches training on a single NVIDIA A100 GPU and stores logs in the configured output directory.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{siddika2025fedprotokd,
  title={Dual-Distilled Heterogeneous Federated Learning with Adaptive Margins for Trainable Global Prototypes},
  author={Siddika, Fatema and Hossen, Md Anwar and Zhang, Wensheng and Sharma, Anuj and Muñoz, Juan Pablo and Jannesari, Ali},
  journal={CCGrid 2026},
  year={2026}
}
```
