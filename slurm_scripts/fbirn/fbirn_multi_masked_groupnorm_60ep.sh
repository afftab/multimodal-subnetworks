#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 24
#SBATCH --mem=120g
#SBATCH -p qTRDGPUH
#SBATCH -t 7200
#SBATCH --gres=gpu:A100:1
#SBATCH -J fbirn_m_gn_60ep
#SBATCH -D /data/users2/maftab1/multimodal-subnetworks
#SBATCH -o /data/users2/maftab1/multimodal-subnetworks/_out/fbirn_multimodal_%A_groupnorm_allSubj_sparsity7_60epochs.out
#SBATCH -A psy53c17
sleep 10s
echo "Running on host: $HOSTNAME" >&2
echo "Job ID: $SLURM_JOB_ID" >&2
echo "TMPDIR is: $TMPDIR" >&2
export TMPDIR=/tmp
source /data/users2/maftab1/miniconda3/bin/activate fbirn-test
echo "Using python from: $(which python)"
echo "Conda environment: $CONDA_DEFAULT_ENV"
export HYDRA_FULL_ERROR=1
export PYTHONFAULTHANDLER=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export WANDB_X_STATS_SAMPLING_INTERVAL=2

export HYDRA_RUN_DIR=/data/users2/maftab1/multimodal-subnetworks/slurm_scripts/hydra_runs
mkdir -p $HYDRA_RUN_DIR

ulimit -n 65536

START=$(date +%s)
echo "Job started: $(date)"

dataset="fbirn"
modality="multimodal"
for SPARSITY in 0.7; do
    echo "===== Running sparsity=${SPARSITY} ====="
    python3 train_script_rev.py \
        --config-name new_conf \
        --config-dir conf \
        experiment.experiment_name=${dataset}_${modality}_lz4_sps${SPARSITY}_groupnorm_60ep \
        experiment.collections=$dataset \
        experiment.dbfields=[falff,smri,dwi] \
        experiment.metafields=[gender_encoded] \
        model.masked=True \
        model.model_channels=64 \
        model.norm_type=groupnorm \
        model.sparsity=${SPARSITY} \
        hydra.run.dir=/data/users2/maftab1/multimodal-subnetworks/slurm_scripts/hydra_runs \
        paths.logdir=/data/users2/maftab1/multimodal-subnetworks/slurm_scripts/logs \
        experiment.numvolumes=6 \
        experiment.train_num_workers=18 \
        experiment.train_prefetches=2 \
        experiment.train_prefetch_factor=4 \
        experiment.train_persistent_workers=True \
        experiment.eval_num_workers=12 \
        experiment.eval_prefetches=2 \
        experiment.eval_prefetch_factor=4 \
        experiment.eval_persistent_workers=True \
        model.snip_batch_size=10 \
        experiment.cv_folds=5 \
        experiment.epochs=60
    echo "===== Done sparsity=${SPARSITY} ====="
done

END=$(date +%s)
echo "Job ended: $(date)"
echo "Elapsed: $(( (END - START) / 3600 ))h $(( ((END - START) % 3600) / 60 ))m $(( (END - START) % 60 ))s"

sleep 10s
echo "Job $SLURM_JOB_ID completed"
