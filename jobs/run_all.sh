#!/bin/bash
# We run the full TF-IDF, BM25, DPR on FiQA and SQuAD.
#BSUB -J dpr_all
#BSUB -q gpuv100
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8000]"
#BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 16:00
#BSUB -o logs/dpr_all_%J.out
#BSUB -e logs/dpr_all_%J.err

source jobs/env.sh
DATA="/work3/$USER/dpr/data"

python main.py -m base_path=$DATA retriever=tf_idf,bm25,dpr top_k=1,5,10,20
python main.py -m base_path=$DATA dataset=squad evaluate_train=false retriever=tf_idf,bm25,dpr top_k=1,5,10,20
python main.py -m base_path=$DATA retriever=dpr model=bert top_k=1,5,10,20
python main.py -m base_path=$DATA dataset=squad evaluate_train=false retriever=dpr model=bert top_k=1,5,10,20