# Graph-Conditioned Few-Shot Authorship Style Transfer

Code for the progress report. Given a source text and K reference texts of an unseen target author, the system rewrites the source in the target author's style while preserving its meaning.

- **Stage 1 (style encoder).** Each reference text becomes a typed linguistic graph (token, sentence and document nodes; sequential, hierarchical and repetition edges). A compact relational encoder is trained with contrastive learning to embed texts of the same author close together.
- **Stage 2 (rewriter).** The encoder is frozen. T5-v1.1-large, with LoRA and decoder-layer FiLM, learns to reconstruct a text from its paraphrase, conditioned on the author embedding.
- **Inference.** Five paraphrases of the source are rewritten with style guidance, and the best candidate is selected with a style encoder and a meaning score.

## Contents

```text
assets/                  frozen graph label vocabulary and Blog encoder author split (ids only)
configs/                 one JSON file per experiment
style_graphs/            spaCy-based graph extraction and drawing
style_transfer_v1/       library: graphs, relational encoder, rewriter, training, inference, metrics
scripts/preprocessing/   datasets, graphs, paraphrases, benchmarks
scripts/training/        encoders and rewriters
scripts/evaluation/      retrieval and rewriting evaluation
scripts/analysis/        training-free structural diagnostic
scripts/visualization/   graph drawings
```

Datasets, pretrained models, trained checkpoints and results are not included. Third-party baselines (TinyStyler, HyperStyler, AuthorMix, Wegmann, LUAR) are in their own repositories.

## 1. Environment

Linux, an NVIDIA GPU (48 GB for the settings below), conda, and about 150 GB of free disk space. Run every command from the root of this folder, in bash.

```bash
conda create -y -n author-style python=3.13
conda activate author-style
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Hugging Face models (T5-v1.1-large, PEGASUS paraphraser, Wegmann Style-Embedding, MIS, CoLA classifier, GPT-2 large) download automatically on first use. Choose a GPU with `CUDA_VISIBLE_DEVICES`, e.g. `export CUDA_VISIBLE_DEVICES=0`. To try the graphs without any dataset, see section 8.

## 2. Download the data

```bash
mkdir -p data/raw/fasttext data/raw/wegmann_cav data/raw/styll data/pan20_raw artifacts/style_transfer_v1/evaluators
```

| Data | Source | Put it in |
|---|---|---|
| Blog Authorship Corpus (`blogs.zip`, XML, 19,320 files) | Schler et al. (2006) | extract to `data/raw/blogs/*.xml` |
| PAN20 authorship verification, *large* training set | https://zenodo.org/records/3724096 (request access if asked) | `data/pan20_raw/pan20-authorship-verification-training-large/` (the two `.jsonl` files) |
| Reddit CAV, STYLL benchmarks, fastText, LUAR | commands below | |

```bash
CAV=https://raw.githubusercontent.com/nlpsoc/Style-Embeddings/HEAD/Data/train_data
wget -P data/raw/wegmann_cav $CAV/train-210000__subreddits-100-2018_tasks-300000__topic-variable-conversation.zip
wget -P data/raw/wegmann_cav $CAV/dev-45000__subreddits-100-2018_tasks-300000__topic-variable-conversation.tsv

STYLL=https://raw.githubusercontent.com/zacharyhorvitz/TinyStyler/128e735520f215eb6cd55ac10760b68f8b33f269/data/styll_evaluation_data
for f in random.json single.json diverse.json protected_authors.txt; do wget -P data/raw/styll $STYLL/$f; done

wget -P data/raw/fasttext https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M-subword.zip
gdown 13lLj2fK8IycK_EYPJeO7TEmx9knFe0Cv -O artifacts/style_transfer_v1/evaluators/LUAR.pth
```

## 3. Preprocess

Outputs are written once: a finished step prints "already prepared" or refuses to overwrite. Run the steps in this order. `--workers` sets the number of CPU processes.

```bash
PRE=scripts/preprocessing
# Blog: cleaning, author-disjoint splits, checks
python $PRE/preprocess_blog_xml.py --input-dir data/raw/blogs --config configs/data_policy.json --output-dir data/processed/blog_authorship_v8 --work-dir data/interim/blog_authorship_v8
python $PRE/validate_processed_dataset.py --data-dir data/processed/blog_authorship_v8
python $PRE/audit_split_distributions.py --data-dir data/processed/blog_authorship_v8 --output artifacts/split_audit.json   # optional

# Blog: retrieval protocol and linguistic graphs
python $PRE/prepare_retrieval_protocol.py
python $PRE/prepare_blog_matched.py --workers 32
python $PRE/prepare_blog_validation_graphs.py --workers 32
python $PRE/prepare_lexical_graphs.py --workers 32
python $PRE/prepare_blog_p32.py --workers 32
python $PRE/prepare_topic_track.py

# Reddit (the fastText table covers Blog and Reddit tokens, so it comes after the Reddit protocol)
python $PRE/prepare_reddit_protocol.py --workers 32
python $PRE/prepare_fasttext_table.py
python $PRE/prepare_reddit.py --workers 32

# PAN20
python $PRE/profile_pan20.py
python $PRE/prepare_pan20.py --workers 32
python $PRE/prepare_pan_fasttext.py
```

## 4. Train and evaluate the style encoders

Every training script evaluates retrieval on the development protocol when it finishes and writes `best.pt` and `results.json` (R@1 and MRR at K = 1, 3, 5). Seeds: 20261117, 20261118, 20261119.

```bash
GRAPHS=artifacts/style_transfer_v1/encoder_q_v1/data/lexical_graphs_p32.pt
COMMON="--max-rank 32 --hidden 128 --batch-authors 192 --selection map --patience 10 --max-steps 6000 --device cuda:0"
SEED=20261117
ENC=scripts/training/train_encoder.py

# Blog, full-word: graph, HTF, convolution, flat Transformer, no-edge
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical ft+word+char --edges hier rep seq --lr 2e-3 --name w12_full_hierrepseq_s$SEED
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical ft+word+char --edges --mixer hier_transformer_nested --pos-init small --lr 5e-4 --name w13_full_htfnsp_s$SEED
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical ft+word+char --edges --mixer conv --pos-init none --lr 2e-3 --name w13_full_convnp_s$SEED
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical ft+word+char --edges --mixer transformer_nested --pos-init small --lr 1e-3 --name w13_full_tfnsp_s$SEED
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical ft+word+char --edges --lr 2e-3 --name w10_full_noedges_s$SEED

# Blog, word-masked: graph, HTF
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical none --edges dep hier seq --lr 2e-3 --name w10_masked_ref_s$SEED
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical none --edges --mixer hier_transformer_nested --pos-init small --lr 5e-4 --name w13_masked_htfnsp_s$SEED

# Edge ablation (with the no-edge and hier+rep+seq runs above)
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical ft+word+char --edges seq --lr 2e-3 --name w11_full_seq_s$SEED
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical ft+word+char --edges hier seq --lr 2e-3 --name w11_full_hierseq_s$SEED
python $ENC --data $GRAPHS $COMMON --seed $SEED --lexical ft+word+char --edges dep hier seq --lr 2e-3 --name w10_full_ref_s$SEED
```

Raw-text encoders trained from scratch on the same authors (the graph row of that table uses the last command, selected by triplets):

```bash
TEXT="--data artifacts/style_transfer_v1/encoder_q_v1/data/matched_blog_p32.pt --max-rank 32 --batch-authors 192 --max-steps 6000"
python scripts/training/train_text_encoder.py $TEXT --encoder char_small --lr 5e-4
python scripts/training/train_text_encoder.py $TEXT --encoder bpe_small --lr 1e-3
python scripts/training/train_text_encoder.py $TEXT --encoder roberta --lr 5e-5
python scripts/training/train_text_encoder.py $TEXT --encoder roberta --lr 5e-5 --selection map --patience 10   # three-seed RoBERTa row (add --seed)
python $ENC --data $GRAPHS --max-rank 32 --hidden 128 --batch-authors 192 --max-steps 6000 --lexical ft+word+char --edges dep hier seq --lr 2e-3 --name q5_h128_b192_s$SEED
```

Reddit (train, then evaluate on the CAV development protocol):

```bash
REDDIT=artifacts/style_transfer_v1/encoder_r_v1/data/lexical_graphs_reddit_p32.pt
RUNS=artifacts/style_transfer_v1/encoder_phaseB_v1/runs
python $ENC --data $REDDIT $COMMON --ft-extended --lexical ft+word+char --edges hier rep seq --lr 2e-3 --name r1_reddit_graph_hierrepseq_s20261117
python $ENC --data $REDDIT $COMMON --ft-extended --lexical ft+word+char --edges --mixer hier_transformer_nested --pos-init small --lr 5e-4 --name r1_reddit_htfnsp_s20261117
python $ENC --data $REDDIT $COMMON --ft-extended --lexical ft+word+char --edges --mixer transformer_nested --pos-init small --lr 1e-3 --name r1_reddit_tfnsp_s20261117
python $ENC --data $REDDIT $COMMON --lexical none --edges hier seq --lr 2e-3 --name r1_reddit_masked_hierseq_s20261117
python $ENC --data $REDDIT $COMMON --lexical none --edges --mixer hier_transformer_nested --pos-init small --lr 5e-4 --name r1_reddit_masked_htfnsp_s20261117
for r in graph_hierrepseq htfnsp tfnsp masked_hierseq masked_htfnsp; do
  python scripts/evaluation/evaluate_reddit_retrieval.py --kind graph_v2 --run $RUNS/r1_reddit_${r}_s20261117 --name r1_reddit_${r}_s20261117
done
```

PAN20 (native and cross-fandom retrieval):

```bash
PAN=scripts/training/train_pan_encoder.py
python $PAN --lexical none --mixer graph --edges hier seq --lr 2e-3 --seed $SEED --device cuda:0 --name pan_masked_hierseq_s$SEED
python $PAN --lexical none --mixer hier_transformer_nested --pos-init small --lr 5e-4 --seed $SEED --device cuda:0 --name pan_masked_htfn_s$SEED
python $PAN --lexical none --mixer graph --edges --lr 2e-3 --seed $SEED --device cuda:0 --name pan_masked_noedge_s$SEED
python $PAN --lexical ft+word+char --mixer graph --edges hier seq --lr 2e-3 --seed $SEED --device cuda:0 --name pan_full_hierseq_s$SEED
python $PAN --lexical ft+word+char --mixer hier_transformer_nested --pos-init small --lr 5e-4 --seed $SEED --device cuda:0 --name pan_full_htfn_s$SEED
```

## 5. Prepare rewriting data

Build reconstruction targets, paraphrase them, filter the pairs, and cache the style vectors of the frozen encoders (seed 20261117 from section 4).

```bash
DATA=artifacts/style_transfer_v1/stage1_data
python $PRE/build_rewriting_episodes.py --config configs/blog_data.json
python $PRE/build_rewriting_episodes.py --config configs/reddit_data.json
python $PRE/build_pan_rewriting_data.py --config configs/pan_data.json     # also builds the PAN benchmark

prepare() {   # name  data config  selection split
  for s in train $3; do
    python $PRE/paraphrase.py --config configs/$2.json --input $DATA/$1/$s.episodes.jsonl --output $DATA/$1/$s.neutralized.jsonl --device cuda:0
    python $PRE/filter_pairs.py --config configs/$2.json --input $DATA/$1/$s.neutralized.jsonl --output-prefix $DATA/$1/$s --device cuda:0
  done
}
prepare scale_v2 blog_data validation
prepare reddit_v1 reddit_data validation
prepare pan_v1 pan_data dev

python $PRE/preparse.py --config configs/blog_graph.json --input $DATA/scale_v2/train.pairs.jsonl $DATA/scale_v2/validation.pairs.jsonl --kind post --workers 32
python $PRE/preparse.py --config configs/reddit_graph.json --input $DATA/reddit_v1/train.pairs.jsonl $DATA/reddit_v1/validation.pairs.jsonl --kind post --workers 32
for c in blog_graph blog_htf; do python $PRE/embed_styles.py --config configs/$c.json --input $DATA/scale_v2/train.pairs.jsonl $DATA/scale_v2/validation.pairs.jsonl --device cuda:0; done
for c in reddit_graph reddit_htf; do python $PRE/embed_styles.py --config configs/$c.json --input $DATA/reddit_v1/train.pairs.jsonl $DATA/reddit_v1/validation.pairs.jsonl --device cuda:0; done
for c in pan_graph pan_htf; do python $PRE/embed_styles.py --config configs/$c.json --input $DATA/pan_v1/train.pairs.jsonl $DATA/pan_v1/dev.pairs.jsonl --device cuda:0; done
```

Benchmarks (the PAN benchmark was built above):

```bash
BENCH=artifacts/style_transfer_v1/benchmarks
python $PRE/build_benchmark.py --track B --name blog_dev_pilot_20261113
for s in random single diverse; do python $PRE/build_benchmark.py --track A --shard $s --name styll_$s; done
for b in blog_dev_pilot_20261113 pan_dev_long_v1 styll_random styll_single styll_diverse; do
  python $PRE/paraphrase.py --config configs/base.json --input $BENCH/$b/sources.jsonl --output $BENCH/$b/sources.neutralized.jsonl --id-key source_id --text-key source_text --num-return-sequences 5 --device cuda:0
done
```

## 6. Train the rewriters

Reported setting: four GPUs, global batch size 64.

```bash
export NCCL_P2P_DISABLE=1     # needed on some multi-GPU servers
for c in blog_graph blog_htf reddit_graph reddit_htf pan_graph pan_htf pan_nostyle; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/training/train_rewriter.py --config configs/$c.json --seed 1 --run-name $c --distributed --device cuda
done
```

One GPU (same global batch by gradient accumulation; slower): `python scripts/training/train_rewriter.py --config configs/blog_graph.json --seed 1 --run-name blog_graph --device cuda:0`. Continue an interrupted run with `--resume`. Add `--max-steps 2` for a quick test, with a different `--run-name`.

## 7. Generate and score

Guided best-of-five decoding, then AWAY / TOWARDS / SIM / JOINT with confidence intervals:

```bash
generate() {   # benchmark  config
  python scripts/evaluation/run_benchmark.py --benchmark $1 --config configs/$2.json --system style_prefix --checkpoint artifacts/style_transfer_v1/runs/$2/checkpoints/best.pt --name $2_g2_r5 --input-mode neutralized --guidance-scale 2 --rerank 5 --device cuda:0
}
score() {      # benchmark  domain
  python scripts/evaluation/score_benchmark.py --benchmark $1 --predictions $2_graph_g2_r5 $2_htf_g2_r5 --compare $2_graph_g2_r5 $2_htf_g2_r5 --output-name main --device cuda:0
}
for e in graph htf; do
  generate blog_dev_pilot_20261113 blog_$e
  generate pan_dev_long_v1 pan_$e
  for s in random single diverse; do generate styll_$s reddit_$e; done
done
score blog_dev_pilot_20261113 blog
score pan_dev_long_v1 pan
for s in random single diverse; do score styll_$s reddit; done
python scripts/evaluation/score_pan_long.py --benchmark pan_dev_long_v1 --predictions pan_graph_g2_r5 pan_htf_g2_r5 --output-name main --device cuda:0   # passage-level metrics
```

Plain decoding with and without author conditioning on PAN:

```bash
for c in pan_graph pan_nostyle; do
  python scripts/evaluation/run_benchmark.py --benchmark pan_dev_long_v1 --config configs/$c.json --system style_prefix --checkpoint artifacts/style_transfer_v1/runs/$c/checkpoints/best.pt --name ${c}_plain --input-mode neutralized --guidance-scale 1 --rerank 0 --device cuda:0
done
python scripts/evaluation/score_benchmark.py --benchmark pan_dev_long_v1 --predictions pan_graph_plain pan_nostyle_plain --compare pan_graph_plain pan_nostyle_plain --output-name conditioning --device cuda:0
```

Prompted LLM on Blog (any OpenAI-compatible endpoint; API charges apply). Replace `MODEL_NAME`; check the prompt first with `--dry-run`:

```bash
export OPENAI_API_KEY=your_key
python scripts/evaluation/llm_prompt_baseline.py --benchmark blog_dev_pilot_20261113 --tasks-from blog_graph_g2_r5 --model MODEL_NAME --name llm --base-url https://api.openai.com/v1 --dry-run
python scripts/evaluation/llm_prompt_baseline.py --benchmark blog_dev_pilot_20261113 --tasks-from blog_graph_g2_r5 --model MODEL_NAME --name llm --base-url https://api.openai.com/v1
python scripts/evaluation/score_benchmark.py --benchmark blog_dev_pilot_20261113 --predictions llm --output-name llm --device cuda:0
```

## 8. Analysis and visualization

```bash
python scripts/analysis/structure_statistics.py --device cuda:0 --seeds 1 2 3     # training-free structural diagnostic (slow)
python scripts/visualization/visualize_graphs.py --dataset data/processed/blog_authorship_v8/train.jsonl.gz --output-dir artifacts/graph_demo
python scripts/visualization/visualize_graphs.py --no-dataset --output-dir artifacts/graph_demo   # built-in example texts only
```

The visualization draws the syntactic, lexical and discourse views extracted by `style_graphs` as PNG files.

## Where the outputs go

| Output (under `artifacts/style_transfer_v1/`) | Content |
|---|---|
| `encoder_phaseB_v1/runs/<name>/` | Blog and Reddit encoders |
| `encoder_q_v1/runs/`, `encoder_q_v1/reddit_eval/` | raw-text encoders, Reddit retrieval |
| `pan20_v1/runs/<name>/` | PAN encoders |
| `runs/<name>/checkpoints/best.pt` | rewriters |
| `benchmarks/<name>/predictions/`, `benchmarks/<name>/scores/` | rewrites, metrics |

## Notes

- Run names matter: the `configs/*.json` files point to the encoder names above (seed 20261117).
- Out of memory: lower `--forward-batch` for encoders, or `training.batch_size` in the config for rewriters (raise `accumulation_steps` to keep their product at 64).
- The PAN scripts follow the reported runs. PAN stores apostrophes as double quotes; `prepare_pan20.py` repairs them before parsing, but the benchmark's reference texts are the original strings. Some PAN stories by one author overlap.
- The corpora have their own licences (the Blog corpus is for non-commercial research).
