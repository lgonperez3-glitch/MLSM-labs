# Lab 5 — Text-Audio Models

This folder contains the improved version of the reference notebook for the final MLSM laboratory.

## Notebook

The intended notebook is `10_01_text_audio_models_improved.ipynb`.

It preserves the reference workflow (dataset preparation, CLAP model and latent-space visualization, training, and text-to-audio retrieval evaluation). Code changes are marked inline with `# MODIFIED` and additions with `# NEW`.

## Main improvements

- Keep the original linear CLAP + symmetric InfoNCE model as the baseline.
- Add a nonlinear CLAP-MLP comparison.
- Add batch-hard Triplet Loss as an alternative objective.
- Use reproducible seeds, automatic CPU/GPU selection, and cached resamplers.
- Save the best checkpoint using validation loss.
- Evaluate Recall@1, Recall@10, and Recall@25 using track IDs, with one candidate per unique audio track.
- Compare all trained models with the same retrieval metrics.

## Execution

Open the notebook in Google Colab with a GPU runtime recommended. The first cell installs the required packages; datasets and pretrained encoders are downloaded during execution.

**Validation status:** syntax/structure checked; full training and retrieval evaluation have not been run end-to-end in this environment.
