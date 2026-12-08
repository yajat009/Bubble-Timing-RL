#!/bin/bash
#SBATCH --job-name=course-extract
#SBATCH --account=ynagaraj
#SBATCH --partition=free
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/course_analyses/code/extract_%j.out
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/pub/ynagaraj/envs/bubble/bin/python -u results/course_analyses/code/extract_events.py
