# AMFI-DTA

AMFI-DTA predicts drug–target affinity from molecular and protein graphs, Uni-Mol 2 molecular embeddings, and ESM-2 protein embeddings. This repository provides feature extraction, training, and test-set prediction for the Davis and KIBA benchmarks.

## Installation

The reference environment uses Python 3.10.20 and PyTorch 2.11.0 with CUDA 13.0 on Windows. Create and activate an environment from the repository root.

```bash
conda create -n amfi-dta python=3.10.20 pip
conda activate amfi-dta
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Choose the wheel index for your hardware. For CPU-only installation, use `https://download.pytorch.org/whl/cpu` in the PyTorch installation command. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v2110)

## Data and pretrained models

Place the prepared split CSVs and their corresponding PDB files in `datasets/davis/` and `datasets/kiba/`. The [DeepDTA benchmark files](https://github.com/hkmztrk/DeepDTA/tree/master/data) provide source affinities, target sequences, ligands, and split indices. Use the prepared splits and matching structure files for the AMFI-DTA experiments. The feature scripts consume these inputs directly.

```text
datasets/
  davis/
    train.csv
    test.csv
    structures/
      davis_001_af2.pdb
    p2rank/
      davis_001_residues.csv
      davis_001_predictions.csv
  kiba/
    train.csv
    test.csv
    structures/
      kiba_001_af2.pdb
    p2rank/
      kiba_001_residues.csv
      kiba_001_predictions.csv
pretrained/
  esm2_t36_3B_UR50D/
```

Both split CSVs use the header below. `protein_id` matches the PDB filename prefix exactly. Use the Davis affinity values on the pKd scale and the KIBA scores on their prepared scale. For the reported split sizes, check for 25,046 training and 5,010 test records for Davis, and 98,545 training and 19,709 test records for KIBA.

```csv
compound_smiles,protein_sequence,protein_id,affinity
```

- **ESM-2.** Download `esm2_t36_3B_UR50D` and put the two PyTorch `.bin` shards, their index, `config.json`, `tokenizer_config.json`, `special_tokens_map.json`, and `vocab.txt` in `pretrained/esm2_t36_3B_UR50D/`. The extraction script loads this directory locally. [Hugging Face model files](https://huggingface.co/biohub/esm2_t36_3B_UR50D/tree/main)
- **Uni-Mol 2.** The molecular embedding script selects `model_name="unimolv2"` and `model_size="570m"`. Uni-Mol Tools downloads the checkpoint on first use if it is missing, so allow network access for the first extraction. [Uni-Mol documentation](https://unimol-tools.readthedocs.io/en/latest/quickstart.html)

### Protein pocket inputs

Protein graph extraction reads `structures/{protein_id}_af2.pdb` and `p2rank/{protein_id}_residues.csv` from the selected dataset. The packaged tables were produced with P2Rank `2.6-alpha` and its default model.

Each `p2rank/` directory contains the residue tables, pocket-level summary tables, and `protein_ids.csv`. The mapping records each original P2Rank input name and the SHA-256 checksum of the matched PDB. The graph builder uses the residue tables. The pocket-level tables can be used to inspect pocket scores and ranks.

#### Download and run P2Rank

To regenerate the pocket tables, download and extract [P2Rank 2.6-alpha](https://github.com/rdk/p2rank/releases/tag/2.6-alpha) from the [official releases page](https://github.com/rdk/p2rank/releases). This release requires Java 17 or later. Add the extracted launcher to your `PATH` or invoke it by its full path. The [official user guide](https://github.com/rdk/p2rank/blob/develop/documentation/user-guide.md) covers installation, single-structure and batch prediction, and output columns.

From the AMFI-DTA root, run the default predictor on the exact PDB used for graph extraction. For example:

```bash
prank predict -f datasets/davis/structures/davis_001_af2.pdb -o p2rank_output/davis_001
```

Copy `davis_001_af2.pdb_residues.csv` from the output directory to `datasets/davis/p2rank/davis_001_residues.csv`. To keep the pocket-level summary, copy `davis_001_af2.pdb_predictions.csv` to `datasets/davis/p2rank/davis_001_predictions.csv`. Use the same naming rule for KIBA, with its `protein_id` values and dataset directory.

## Feature extraction

Run these commands from the repository root. Replace `davis` with `kiba` for KIBA.

```bash
python src/featurization/unimol_embeddings.py --dataset davis
python src/featurization/esm2_embeddings.py --dataset davis
python src/featurization/drug_graph.py --dataset davis
python src/featurization/protein_graph.py --dataset davis
```

The scripts write `drug_embeddings.pt`, `protein_embeddings.pt`, `drug_graphs.pt`, and `protein_graphs.pt` to `datasets/<dataset>/features/`. Drug features are keyed by `compound_smiles`, and protein features are keyed by `protein_id`. Keep pretrained weights, generated features, and training runs as local artifacts.

Check that all four feature files match the splits before training.

```bash
python -m src.dataset --dataset davis
python -m src.dataset --dataset kiba
```

## Training and evaluation

```bash
python train.py --dataset davis --epochs 120 --batch-size 128
python train.py --dataset kiba --epochs 120 --batch-size 64
```

Each run writes its configuration, metrics, and EMA checkpoints to `results/<dataset>/run_*/`. Training combines MSE on standardized labels with a weighted pairwise ranking loss. Test metrics are MSE, concordance index (CI), and rₘ², computed on the full test split after restoring predictions to the original label scale.

To evaluate the EMA weights from the final training epoch, pass the completed run directory printed by `train.py`.

```bash
python predict.py --run-dir "path/to/completed/run_directory" --weights last.pt
```

The command writes `test_predictions.csv` in the selected run directory, in the original order of the test CSV. Generate the experiment checkpoints with the training commands above.
