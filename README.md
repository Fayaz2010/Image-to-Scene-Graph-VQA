# Image-to-Scene-Graph Conversion for Token-Efficient VQA

Course project for CSE427. This repository contains a notebook-based pipeline for generating scene graphs from images and comparing visual question answering (VQA) with image and graph inputs.

The custom graph pipeline uses computer vision models for object detection, attribute prediction, and relationship prediction. It does not use an LLM to generate graphs. A frozen multimodal model answers the questions in the controlled VQA experiments.

## Research question

Can a generated scene graph reduce the input tokens used for VQA while preserving answer accuracy? The experiments compare image-based VQA with three generated graph approaches. A graph serialized from the GQA annotations is included as an **oracle reference**; it is not a deployable model. A question-only condition is included as a diagnostic control.

## Repository contents

The project is organized as Google Colab notebooks. Run them in phase order when rebuilding the pipeline:

| Phase | Notebook | What it does |
|---|---|---|
| 1 | `notebooks/01_Dataset_Collection.ipynb` | Selects image IDs, creates the splits, downloads images and saves the initial dataset to Drive. |
| 2 | `notebooks/02_Dataset_Preprocessing.ipynb` | Validates and cleans annotations, selects label vocabularies, and prepares detector data. |
| 3 | `notebooks/03_External_Model_Selection.ipynb` | Checks pretrained RelTR and EGTR scene graph models, GQA label coverage, runtime, and known training-image overlap. |
| 4 | `notebooks/04_Object_Detection.ipynb` | Trains and evaluates the Faster R-CNN object detector. |
| 5 | `notebooks/05_Attribute_Detection.ipynb` | Trains a multi-label ResNet-18 attribute classifier on object crops and evaluates detected-box integration. |
| 6 | `notebooks/06_Relationship_Detection (1).ipynb` | Trains and evaluates the relationship predictor and exports an inference adapter. |
| 7 | `notebooks/07_Scene_Graph_Generation.ipynb` | Integrates the custom pipeline and the RelTR and EGTR graph generators, then freezes comparable graph outputs. |
| 8 | `notebooks/08_VQA_Experiments.ipynb` | Runs the same test questions through the image, three generated-graph, ground-truth-graph, and question-only conditions. |
| 9 | `notebooks/09_Performance_Evaluation.ipynb` | Checks Phase 8 outputs and evaluates accuracy, uncertainty, token use, cumulative cost, graph quality, latency, and memory. |

`PROJECT_PLAN.md` contains the detailed methodology, data contracts, phase notes, and recorded results. Phase 10 research and final report documentation remain future work.

## Dataset

The project uses a custom 5,000-image subset built from Stanford GQA annotations and Visual Genome images. The split is 4,000 train, 500 validation, and 500 test images, with 52,573, 5,917, and 6,158 questions respectively. The custom test set was sampled from official GQA validation data; it is **not** the official GQA test benchmark.

The selected training vocabularies contain 453 object classes, 156 attribute classes, and 37 learned relationship classes. The Phase 2 notebook also retains left/right geometry relations separately. The project uses fixed split files and class mappings; later phases should load these canonical files rather than resampling images or regenerating IDs.

Images, original annotations, processed JSON, checkpoints, predictions, and evaluation outputs are stored in a shared Google Drive folder named `GQA_Project`. They are not included in this Git repository. Access requires an invitation from the project owner. The notebooks expect the folder at `/content/drive/MyDrive/GQA_Project` in Colab (or an adjusted path to an authorized copy).

Expected Drive layout:

```text
GQA_Project/
├── annotations/
├── questions/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── processed/
│   ├── dataset_splits.json
│   ├── class_mappings.json
│   ├── ground_truth_graphs.json
│   ├── cleaned_graphs.json
│   ├── filtered_questions.json
│   ├── object_detection_data.json
│   ├── attribute_detection_data.json
│   └── relationship_detection_data.json
├── models/
└── results/
```

## Running the notebooks

1. Get access to the shared `GQA_Project` Drive folder and add it to your Drive if needed.
2. Open a notebook in Google Colab and connect Drive. Check the first setup cells and confirm the project path and expected files before running long jobs.
3. Run phases in order. Later phases depend on the canonical mappings and outputs written by earlier phases. Use a GPU for model training and VQA inference where available.
4. Keep checkpoints and outputs in Drive. Several notebooks support resumable runs; follow each notebook's run-ID, configuration, and resume instructions.
5. Preserve the recorded test protocol. Choose settings on validation data, then use the held-out custom test split for final evaluation. Do not change mappings or split assignments between phases.

The notebooks contain their runtime-specific installation and version checks. There is no local package or command-line entry point in this repository. Large datasets and model weights should not be committed to Git.

## VQA protocol and recorded results

Phase 8 uses the frozen `Qwen/Qwen2-VL-2B-Instruct` model for every condition, with the same question set and answer instruction. It records a 200-question validation pilot and evaluates all 6,158 custom test questions. Accuracy is normalized exact match. The Phase 9 notebook verifies coverage and score reproduction, and uses paired image-level bootstrap resampling for uncertainty.

Recorded all-test results:

| Condition | Accuracy | Mean input tokens | Input-token reduction vs image |
|---|---:|---:|---:|
| Image + question | 67.782% | 317.779 | — |
| Custom graph + question | 38.113% | 160.428 | 49.516% |
| RelTR graph + question | 41.393% | 177.703 | 44.080% |
| EGTR graph + question | 41.263% | 186.262 | 41.386% |
| GQA ground-truth graph + question (oracle) | 67.928% | 264.601 | 16.734% |
| Question only (blind control) | 35.775% | 50.816 | 84.009% |

Graph inputs reduced measured input tokens by 41–50% per question without caching, but their answer accuracy was substantially lower than image input. A symmetric context-caching calculation estimated 15–18% fewer tokens; this is an accounting estimate, not a measured inference run. The ground-truth graph nearly matched image accuracy, suggesting generated graph quality is a major bottleneck. The custom graph's 2.3-point advantage over the question-only control on all test questions was not significant on the common subset. Overall, the hypothesis of reducing tokens while maintaining accuracy was not supported by these results.

These are results from the recorded notebook runs, not a claim that the data and Drive artifacts are bundled here. Phase 9 notes that graph-generation and VQA timings were measured in separate sessions. The subset is small, annotations and vocabularies are incomplete, and the blind control shows that question-answer priors contribute to the measured accuracy.

## Reproducibility and limitations

- Use the saved `dataset_splits.json` and `class_mappings.json` in every phase.
- Record the notebook settings, model revisions, runtime, and output paths when rerunning experiments. Checkpoint and result paths are run-specific in Drive.
- Phase 3 found known overlap between Visual Genome pretraining images and the canonical GQA validation/test IDs and created exclusion allowlists. It also reports unresolved source/checkpoint usage-term checks for the external models. Review those terms before redistribution.
- The object detector's recorded test mAP is 7.68%; errors can propagate through attributes and relationships into generated graphs and VQA.
- RelTR and EGTR do not predict object attributes. External graph comparisons therefore have a different attribute capability from the custom pipeline.
- Token counts come from the Qwen processor. Local inference latency is not an API cost estimate.

For the full assumptions, schemas, evaluation definitions, and limitations, see [`PROJECT_PLAN.md`](PROJECT_PLAN.md) and the relevant notebook.

## Citation and source data

The dataset is based on [Stanford GQA](https://cs.stanford.edu/people/dorarad/gqa/) and Visual Genome image metadata. External scene graph model references and pinned revisions are documented in the Phase 3 notebook and project plan. Please cite the original dataset and model papers when using their data or methods.
