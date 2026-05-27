# **HDAKD-FL**

## Environment
```bash
pip install -r requirements.txt
```

## Preparation
```bash
│  main.py
├─create_answer
│      create_answer_txt.py
│      extract_roberta_features.py
├─data
│  ├─finetune_arrows        
├─download
│  ├─external_data
│  │  │  adj_matrix.pt
│  │  │  organ_disease_info.pt
│  │  ├─SLAKE
│  │  └─VQA_RAD
│  ├─pretrained
│  │      m3ae.ckpt
│  └─roberta-base
├─m3ae
├─prepro
│  ├─prepro_finetuning.py
└─run_scripts
```

### Dataset
We used the [VQA-RAD](https://www.nature.com/articles/sdata2018251), and [SLAKE](https://ieeexplore.ieee.org/abstract/document/9434010) datasets. Then generate the corresponding arrow file using `prepro/prepro_finetuning.py`.

### External data
Download `m3ae.ckpt` and `external_data` provided by [M3AE](https://github.com/zhjohnchan/M3AE) and [LaPA](https://github.com/GaryGuTC/LaPA_model) .

### Generate candidate answers feature
```bash
python create_answer/create_answer_txt.py
python create_answer/extract_roberta_features.py
```

## Train
```bash
bash run_scripts/train.sh
```

## Test
```bash
bash run_scripts/test.sh
```

## Acknowledgement
Our HDAKD-FL referenced their code, thank you for their work and sharing:

+ [M3AE](https://github.com/zhjohnchan/M3AE)
+ [LaPA](https://github.com/GaryGuTC/LaPA_model)

