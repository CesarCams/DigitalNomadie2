# Twitter sentiment analysis

**EPFL · Machine learning** · [Training and inference scripts](https://github.com/CesarCams/Connection_to_scitas) · [Ethics report](DigitalNomadie_Ethics.pdf)

How much does a tweet classifier gain from adapting a language model to the task? This project explores binary sentiment classification using word vectors, pretrained sentence representations and fine-tuned transformers.

## Where to start

The [organized scripts](clean%20scripts/readme.md) collect the main stages in one folder. Follow [embedding extraction](clean%20scripts/save_embeddings.py) into [classifier selection](clean%20scripts/classifier_optimization.py), or start with [transformer fine-tuning](clean%20scripts/fine_tuning.py). The root notebooks below document individual experiments.

## Explore the experiments

| Approach | Where to start | What changes |
| --- | --- | --- |
| Word embeddings | [GloVe notebook](classifier_glove.ipynb) | Represent tweets using word vectors. |
| Pretrained encoders | [MiniLM](classifier_allMiniLM.ipynb) · [Twitter RoBERTa](classifier_twitterroberta.ipynb) | Compare general-purpose and Twitter-specific representations. |
| Classifier selection | [MLP cross-validation](mlp_cross_validation.py) | Evaluate an MLP on saved features using five folds, accuracy and F1. |
| End-to-end fine-tuning | [MiniLM](fine_tuning_miniLM.py) · [Twitter RoBERTa](fine_tuning_twitter_roberta.py) | Update the encoder weights for positive and negative sentiment labels. |

## Reading the results

The five-fold evaluation applies to the MLP experiment. The separate [training repository](https://github.com/CesarCams/Connection_to_scitas) contains prediction submissions for several model variants. Comparing those variants requires a common labeled evaluation split.

## Running the code

The notebooks and scripts reflect the original coursework environment. Check the dataset and checkpoint paths before running them. The MLP cross-validation script expects saved features and labels in `features_output/`. The fine-tuning scripts read labeled tweets from `twitter-datasets/` and use PyTorch and Hugging Face Transformers.
