# Image-to-Scene-Graph Conversion for Token-Efficient Visual Question Answering

**Course:** CSE427 | **Repository:** [Image-to-Scene-Graph-VQA](https://github.com/Fayaz2010/Image-to-Scene-Graph-VQA)

## 1. Purpose and research question

Build a computer vision pipeline that automatically converts an image into a structured scene graph containing objects, attributes and relationships. Compare traditional image-based VQA against our custom scene graph generation approach and two existing scene graph generation models (to be selected). Retain the original GQA ground-truth graph as an additional oracle reference. Investigate graph accuracy, VQA answer accuracy, execution time, token consumption and cumulative token consumption when multiple questions are asked about the same image.

The graph generator must be a non-LLM computer vision pipeline. A pretrained, frozen multimodal question-answering model will be used for controlled comparisons. Token savings, accuracy and research novelty are hypotheses, not established results.

## 2. Instructions for developers and AI assistants

This file is the project roadmap and handover document, not a team assignment list. Any contributor can implement an available phase.

Before beginning a phase:

1. Clone or update the repository and read this file, README.md and the existing notebooks.
2. Identify the requested phase and verify its prerequisites and actual completion status from the repository and Drive. Do not assume proposed models have been implemented.
3. Use the shared dataset and mappings described below. Never independently resample images or change label IDs.
4. Work in Google Colab, one notebook per phase, and use GitHub for code version control.
5. When mentoring a developer, give one step at a time: numbered title, short description for a Colab Markdown/text cell, code cell, explanation of why, and expected checks. Wait for actual output before treating the step as complete.
6. Use validation data for model selection; reserve test data for final evaluation. Never invent metrics, logs or completed work.
7. Record architectural decisions, dependencies, parameters, output locations, limitations and results. Update this roadmap when agreed decisions change.

Suggested prompt for another AI assistant:

> Read PROJECT_PLAN.md and the existing notebooks in my cloned repository. I want to implement Phase [number]. Follow the existing dataset splits, class mappings, Drive structure and model interfaces. First verify prerequisites and explain the proposed approach. Guide me one step at a time with Colab text cells and code cells. Do not repeat completed preprocessing or assume a model is trained. Ask for actual outputs before proceeding. Flag any proposed change that affects other phases.

A private GitHub repository and a shared Google Drive folder are not automatically visible to another AI account. Upload this file and relevant notebooks to that account or grant access through a supported connector. Never share passwords, tokens or credentials.

## 3. Tools and environment

| Tool | Purpose |
|---|---|
| Python 3 | Primary implementation language |
| Google Colab | Notebook development and cloud compute |
| Google Drive | Persistent images, annotations, checkpoints and results |
| PyTorch, torchvision | Detection models, transfer learning, datasets and inference |
| Pillow, NumPy | Image decoding and numerical operations |
| pandas, Matplotlib | Analysis and plots |
| scikit-learn, torchmetrics / pycocotools | Appropriate classification and detection metrics |
| Hugging Face Transformers | Candidate frozen VQA model and processor |
| Git, GitHub, VS Code | Local code editing, branches, reviews and version control |

Use CPU for preprocessing and lightweight analysis, GPU for training and VQA inference. Record installed package versions, CUDA/device information, seeds and model revisions in each notebook. The packages and architectures for future phases are proposed; verify compatibility in the actual runtime before installing or training. Use Colab-compatible batch sizes, mixed precision where supported, and resumable checkpoints.

## 4. Shared Google Drive setup (required)

The existing dataset is in the original developer's Google Drive folder named `GQA_Project`. Ask that developer for the actual sharing link or invitation; no verified share URL or folder ID is available in this document. Do not download another independent dataset unless the shared copy is unavailable and the team agrees on recovery.

Each contributor should accept the sharing invitation using their own Google account. In Drive, locate the shared folder and add a shortcut to My Drive named `GQA_Project` if permitted. Alternatively, use an authorized local copy or a different explicit path. Viewer access is sufficient for reading; writing to shared model/results folders requires permission. Do not overwrite another contributor's outputs.

First Colab code cell:

```python
from google.colab import drive
from pathlib import Path
import json

drive.mount('/content/drive')
PROJECT_ROOT = Path('/content/drive/MyDrive/GQA_Project')
assert PROJECT_ROOT.is_dir(), 'Check shared Drive access and PROJECT_ROOT path'
PROCESSED = PROJECT_ROOT / 'processed'
IMAGES = PROJECT_ROOT / 'images'
MODELS = PROJECT_ROOT / 'models'
RESULTS = PROJECT_ROOT / 'results'
with (PROCESSED / 'dataset_splits.json').open() as f:
    dataset_splits = json.load(f)
with (PROCESSED / 'class_mappings.json').open() as f:
    class_mappings = json.load(f)
for split, expected in [('train', 4000), ('val', 500), ('test', 500)]:
    assert len(dataset_splits[split]) == expected
    assert (IMAGES / split).is_dir()
print('Shared project root:', PROJECT_ROOT)
```

If a shortcut is not accessible in Colab, inspect `/content/drive/MyDrive` and configure `PROJECT_ROOT` to an accessible authorized copy. The path above is the established original path, not a guarantee that every collaborator has the same mount layout. For read-only data, set separate writable model/results roots in your own Drive, then coordinate publishing approved outputs to the shared folder.

### Drive directory structure

```text
GQA_Project/
├── annotations/                 # Original scene graph annotations
├── questions/                   # Original question annotations
├── images/
│   ├── train/                   # 4,000 JPEGs
│   ├── val/                     # 500 JPEGs
│   └── test/                    # 500 JPEGs
├── processed/
│   ├── dataset_splits.json
│   ├── class_mappings.json
│   ├── ground_truth_graphs.json
│   ├── cleaned_graphs.json
│   ├── filtered_questions.json
│   ├── object_detection_data.json
│   ├── attribute_detection_data.json
│   └── relationship_detection_data.json
├── models/                      # Checkpoints (future phases)
└── results/                     # Predictions and evaluation (future phases)
```

Images use GQA image IDs; inspect actual filenames before constructing paths. Processed annotation dictionaries are grouped by `train`, `val`, `test` and then image ID (except questions, which are keyed by question ID within a split). JSON IDs are strings; reverse numeric label mapping keys become strings when loaded from JSON. Inspect a sample before writing a dataset loader.

### Existing dataset facts

Source: [Stanford GQA](https://cs.stanford.edu/people/dorarad/gqa/) and Visual Genome image metadata. Seed 42; custom train/validation drawn from official GQA train, custom test drawn from official GQA validation. This is not the official GQA test benchmark.

| Item | Verified or reported result |
|---|---:|
| Images | 5,000 |
| Train / validation / test | 4,000 / 500 / 500 |
| Questions (train / val / test) | 52,573 / 5,917 / 6,158 |
| Total questions | 64,648 |
| Corrupt / exact duplicate images | 0 / 0 |
| Corrected boxes / removed objects | 857 / 8 |
| Remaining annotated objects | 83,222 |
| Selected object / attribute / learned relation classes | 453 / 156 / 37 |
| Additional proposed geometry relations | left, right (use exact mapping names) |

All eight processed JSON files were successfully reloaded and verified at the end of Phase 2. The selected vocabularies were derived from training frequencies only (object >=20, attribute >=20, non-left/right relation >=50). They are initial configurations; any changes require coordination and versioning. Preserve original ground truth for the additional reference experiment.

## 5. Project roadmap

| Phase | Work | Notebook or artifact | Status |
|---|---|---|---|
| 1 | Dataset collection | `01_Dataset_Collection.ipynb` | Completed |
| 2 | Dataset preprocessing | `02_Dataset_Preprocessing.ipynb` | Completed; push reported, merge not independently verified |
| 3 | External scene graph model selection and feasibility | `03_External_Model_Selection.ipynb` | Technical feasibility and overlap audit verified. Model selection conditional. |
| 4 | Object detection | `04_Object_Detection.ipynb` | Initial baseline trained and evaluated |
| 5 | Attribute detection | `05_Attribute_Detection.ipynb` | Completed (reported by project owner) |
| 6 | Relationship detection | `06_Relationship_Detection.ipynb` | Completed (reported by project owner) |
| 7 | Custom and external scene graph generation | `07_Scene_Graph_Generation.ipynb` | Completed (reported by project owner) |
| 8 | Four-way VQA comparison and ground-truth reference | `08_VQA_Experiments.ipynb` | Completed; Phase 9 verifies all six conditions and reproduces saved scores on the 6,158 test questions |
| 9 | Graph, VQA and efficiency evaluation | `09_Performance_Evaluation.ipynb` | Completed; notebook includes validation, metrics, uncertainty, token/cumulative cost analysis, plots and conclusions |
| 10 | Research and documentation | `docs/` and README | Pending |

Phase 3 must be completed before finalizing external-model integration. Phases 4–6 can start independently using ground-truth annotations. Phase 7 integrates the custom component outputs and selected external model outputs. The traditional-image and ground-truth-reference experiments can begin before generated graphs are ready, but the custom and external-model graph experiments require their respective graph outputs. Phase 9 depends on comparable experiment results. Phase 10 literature review can begin earlier; final conclusions require actual results.

## 6. Detailed implementation path

### Phase 1 — Dataset collection (completed)

**Goal:** Obtain images, balanced questions and scene graphs with reproducible disjoint splits.

**Tools:** requests, zipfile, json, Pillow, Python random, Google Drive.

Work: download official scene graphs and balanced question annotations; intersect eligible image IDs; sample with seed 42; create custom train/val/test; match Visual Genome URLs; download and verify 5,000 RGB JPEG images; back up data to Drive. Existing notebook is the source of truth for acquisition details.

**Outputs:** `images/`, `annotations/`, `questions/`, `processed/dataset_splits.json`. No need to rerun unless recovering data.

### Phase 2 — Dataset preprocessing (completed)

**Goal:** Prepare reproducible training annotations for each detector and preserve VQA baselines.

**Tools:** Python, Pillow, hashlib, collections.Counter, json.

Work: filter graphs/questions; verify images and exact duplicates; validate and clip boxes, remove unusable objects and dangling relationships; inspect annotation integrity; analyze training class frequencies; select vocabularies; build class mappings and task-specific data; save and reload for verification.

**Outputs:** all eight JSON files listed in Section 4. Original graph annotations remain separate from cleaned graphs.

### Phase 3 — External scene graph model selection and feasibility (technical verification complete, selection conditional)

**Goal:** Verify two pretrained scene graph generators for controlled comparison on the existing GQA splits.

**Status and candidate roles.** Both models passed the ten-image Colab feasibility test. Step 11.40 reloaded and verified all ten saved graphs for each model against the same validation IDs and canonical input hashes. Both models reproduced the first graph exactly on their recorded CPU runs. RelTR remains the proposed External Model 1 and EGTR the proposed External Model 2. The verified report records a conditional recommendation and leaves selection open until RelTR source permission and both checkpoint usage terms are confirmed.

| Candidate | Verified CPU run | Upstream source revision | Checkpoint |
|---|---|---|---|
| RelTR | `20261201T190607Z-cbf71f3f` | `fca7397e9aaeccd95541e83afa4b971f3fa89014` | Visual Genome `checkpoint0149.pth` |
| EGTR | `20261201T193702Z-9661b1d6` | `7f87450f32758ed8583948847a8186f2ee8b21e3` | Official full Visual Genome EGTR release |

**Graph accuracy and efficiency.** Step 11.42 verified the paired comparison using exact labels, greedy one-to-one object matching at IoU ≥ 0.50, and directed-edge matching on mapped endpoints. The full smoke test covered the same ten validation images for both models. Six of those images remained after excluding known training overlaps.

| Measure | RelTR | EGTR |
|---|---:|---:|
| Full smoke test, object matches and F1 | 36 / 117 predictions / 127 reference, 29.51% | 34 / 148 predictions / 127 reference, 24.73% |
| Full smoke test, directed-edge matches and F1 | 4 / 109 predictions / 400 reference, 1.57% | 6 / 794 predictions / 400 reference, 1.01% |
| Six retained images, object matches and F1 | 11 / 62 predictions / 72 reference, 16.42% | 9 / 94 predictions / 72 reference, 10.84% |
| Six retained images, directed-edge matches and F1 | 1 / 55 predictions / 236 reference, 0.69% | 1 / 474 predictions / 236 reference, 0.28% |
| Six retained images, object / edge F1 on the common vocabulary | 23.66% / 4.55% | 14.63% / 0.53% |
| Median CPU forward / graph generation per image | 4.46 s / 4.48 s | 18.28 s / 18.33 s |
| Linux process peak RSS | 2.18 GiB | 4.00 GiB |
| Exact GQA object / learned predicate coverage | 135/453 (29.8%) / 23/37 (62.2%) | 135/453 (29.8%) / 23/37 (62.2%) |

**Prediction filtering and limitations.** RelTR requires subject, predicate and object scores above 0.30 and retains only triplet endpoints as nodes. EGTR keeps object queries above 0.30, retains isolated nodes, and ranks up to 100 directed edges per image using predicate, connectivity and object scores. On the six retained images, truncating both models to the smaller edge count per image left 53 predictions each. RelTR retained its single matching edge and EGTR retained zero. RelTR had higher observed F1 and lower median runtime in these runs, while the edge counts show how the filtering policies affect precision and recall. These small validation samples, incomplete annotations and exact-name alignment limit generalization. Both models omit object attributes and lack exact matches for the two GQA geometry predicates. CPU runtime depends on preprocessing and the recorded environment. Linux RSS covers the lifetime of each Colab process. CUDA memory was unmeasured in both runs.

**Training overlap and common evaluation subsets.** Step 11.41 verified the published COCO-format Visual Genome training manifest shared by both candidates. Its hash matched the EGTR run metadata. The audit matched exact image IDs against the canonical GQA validation and test splits.

| Canonical split | Canonical images | Overlapping IDs for each model | Common evaluation images retained |
|---|---:|---:|---:|
| Validation | 500 | 281 | 219 |
| Test | 500 | 284 | 216 |

The exported allowlists retain canonical order and exclude the union of known matches. The original 4,000/500/500 split assignments, images and class mappings remain canonical. The 219/216 counts are evaluation eligibility counts. Phase 3 scored the ten-image validation smoke test and its six retained images. Test IDs were used only for the overlap audit. Earlier pretraining exposure and image-content duplicates remain outside the audit. [RelTR VG data instructions](https://github.com/yrcong/RelTR/blob/fca7397e9aaeccd95541e83afa4b971f3fa89014/data/README.md) · [EGTR VG data instructions](https://github.com/naver-ai/egtr/tree/7f87450f32758ed8583948847a8186f2ee8b21e3#download-dataset)

**License and release terms.** No repository-wide license was identified at the pinned RelTR revision. EGTR source is Apache-2.0 with third-party terms in its NOTICE. Both authors provide checkpoint downloads. The EGTR checkpoint archive review found no named usage documents. Confirm RelTR source permission and the intended use of both checkpoints before final approval or redistribution. [Pinned RelTR source and release instructions](https://github.com/yrcong/RelTR/tree/fca7397e9aaeccd95541e83afa4b971f3fa89014) · [Pinned EGTR license and release instructions](https://github.com/naver-ai/egtr/tree/7f87450f32758ed8583948847a8186f2ee8b21e3#license)

**Verified Drive outputs.** The executed Colab closeout `20261201T205524Z-57926bbd` saved `phase3_comparison.json`, `training_overlap.json`, `common_evaluation_subset.json`, `license_review.json` and `model_selection.json` under `results/external_models/phase3_closeout/20261201T205524Z-57926bbd/`. The canonical report is `results/external_models/model_selection.json` and records `conditional_recommendation`.

### Phase 4 — Object detection (initial baseline trained and evaluated)

**Status.** Run `frcnn-20261202T065521Z-708e1769` in `notebooks/04_Object_Detection.ipynb` completed all 10 epochs in Google Colab on an NVIDIA Tesla T4. The notebook verified the saved `last.pth`, resumed training partway through epoch 7 and recorded completion. This run is the initial trained object detection baseline for the custom scene graph pipeline.

**Data and model.** The detector uses torchvision Faster R-CNN with a ResNet-50 FPN backbone initialized from COCO V1 weights. Its replacement prediction head has 454 outputs, with the existing 453 GQA object classes at IDs 1–453 and background at ID 0. The run used the canonical 4,000 training, 500 validation and 500 test images with the stored `object_detection_data.json`, `class_mappings.json` and `dataset_splits.json`. The integrity audit verified all 5,000 images and recorded 61,893 selected training boxes and 7,330 selected validation boxes.

**Training configuration.** Batch size 2, seed 42, CUDA mixed precision, and three trainable backbone stages. SGD used an initial learning rate of 0.005, momentum of 0.9 and weight decay of 0.0005. StepLR multiplied the learning rate by 0.1 every four epochs. Training used horizontal flips with probability 0.5. The detector targets a 480-pixel short edge with an 800-pixel long-edge cap. The run saved a resumable checkpoint every 250 steps and around epoch validation. The best checkpoint was selected by validation mAP and used for held-out testing after training completed.

**Verified COCO-style bounding-box metrics.** AP averages over IoU thresholds 0.50–0.95. mAR100 is mean average recall with up to 100 detections per image. Values are percentages.

| Split | mAP | AP50 | AP75 | mAR100 |
|---|---:|---:|---:|---:|
| Validation | 6.91% | 12.38% | 6.90% | 17.23% |
| Held-out test | 7.68% | 13.65% | 7.49% | 18.21% |

**Google Drive artifacts.** Paths below are relative to `/content/drive/MyDrive/GQA_Project/`.

| Artifact | Path |
|---|---|
| Validation-selected weights | `models/object_detection/frcnn-20261202T065521Z-708e1769/best.pth` |
| Resumable training state | `models/object_detection/frcnn-20261202T065521Z-708e1769/last.pth` |
| Validation metrics and predictions | `results/object_detection/frcnn-20261202T065521Z-708e1769/metrics_val.json` and `predictions_val.json` in the same directory |
| Test metrics and predictions | `results/object_detection/frcnn-20261202T065521Z-708e1769/metrics.json` and `predictions.json` in the same directory |
| Run records and plots | `results/object_detection/frcnn-20261202T065521Z-708e1769/` contains `run_config.json`, `dataset_integrity.json`, `training_history.json`, `learning_curves.png` and `visualizations/` |

The prediction exports contain per-image instance IDs, canonical class IDs and names, confidence scores, and absolute XYXY boxes in original-image pixels. They keep up to 50 detections per image at confidence ≥ 0.50. The COCO metrics use the detector's separate low score floor of 0.001.

**Research limitation.** Validation and test mAP are both below 8%, and mAR100 is below 19% on both splits. Missed, mislabeled or poorly localized objects can propagate to attribute crops, relation candidates and downstream VQA. GQA's selected-vocabulary annotations are incomplete, so some plausible detections can be scored as false positives. The figures establish the baseline's measured accuracy on these splits, with downstream impact still to be measured.

### Phase 5 — Attribute detection (completed; reported by project owner)

**Goal:** Predict multiple visual attributes for each detected object.

**Inputs:** `attribute_detection_data.json`, images and class mappings. Each record contains object instance ID, object class ID, XYXY bbox and selected attribute IDs. Train using ground-truth crops; later test robustness to predicted boxes.

**Tools / proposed model:** PyTorch, torchvision, pretrained ResNet-18 or MobileNetV3 crop classifier with 156 outputs; sigmoid and multi-label BCEWithLogitsLoss (or an explicitly justified alternative).

**Steps:** inspect labels; create crop Dataset and multi-hot targets; visualize crops; implement pretrained backbone and classifier; smoke test; address imbalance and incomplete annotation (missing attributes are not necessarily true negatives); train and select on validation; tune confidence thresholds on validation; report micro/macro F1, precision/recall and mAP where appropriate; export inference using an image and object boxes. Evaluate ground-truth crops and separately predicted crops when Phase 4 is available.

**Proposed outputs:** `models/attribute_detection/best.pth`, `results/attribute_detection/` containing training history, metrics, thresholds and predictions. Attribute IDs start at 0.

### Phase 6 — Relationship detection (completed; reported by project owner)

**Goal:** Predict directed semantic relationships between pairs of objects.

**Inputs:** `relationship_detection_data.json`, images, class mappings and cleaned graphs. Positive records contain subject/target IDs, classes, boxes and relationship ID. There are 37 selected learned relationship classes (IDs start at 0).

**Tools / proposed model:** PyTorch, torchvision; a pairwise classifier using subject/target and union-region visual features, geometry and optional object-class embeddings. Use multi-label outputs if a pair has multiple relations; do not force one label without evidence.

**Steps:** inspect pairs and label imbalance; group positives by ordered subject/target pair; design defensible negative sampling or partial-label treatment (unannotated pairs are not proven negatives); build dataset and features; train and validate; tune pair candidate policy and thresholds on validation; report predicate metrics and triplet Recall@K / mean Recall@K where applicable; test using ground-truth boxes and later predicted boxes. Separately validate proposed geometric left/right rules against GQA annotations before adopting them, using exact predicate names from mappings. Control quadratic pair growth and record any top-K limits.

**Proposed outputs:** `models/relationship_detection/best.pth`, `results/relationship_detection/` containing metrics, predictions, configuration and spatial-rule validation. Export a function that accepts image and predicted object instances and returns directed relation triples with confidence.

### Phase 7 — Custom and external scene graph generation (completed; reported by project owner)

**Goal:** Produce comparable custom, External Model 1 and External Model 2 scene graphs and integrate the custom three-component pipeline without using ground-truth information at inference.

**Inputs:** trained checkpoints and configs from Phases 4–6, approved external-model checkpoints/configs from Phase 3, images and shared mappings.

**Tools:** Python, PyTorch, JSON; optional NetworkX for graph inspection, Matplotlib for visualization.

**Steps:** implement separate adapters for the custom pipeline, External Model 1 and External Model 2; load models once; for the custom pipeline, detect objects, assign stable per-image instance IDs, predict attributes on detected crops and relations on detected pairs, apply validated geometry rules if accepted, remove dangling references and duplicates and convert graphs into deterministic compact text; for each external model, preserve its supported output schema and add a documented conversion to the shared graph text format without using GQA ground-truth information at inference; visualize sample graphs from all three methods; measure graph quality against cleaned ground truth using the same object matching policy (class and IoU), attribute and relation metrics and documented label alignment; measure graph-generation latency and peak resources for every method. Freeze thresholds and serialization using validation only.

**Proposed outputs:** for each source, `generated_val.json`, `generated_test.json`, serialized graph text, metrics and generation timing under `results/scene_graphs/<source>/`. Store generation time and status per image. Generate each graph once for reuse across questions.

### Phase 8 — Visual question answering experiments (run; repository integration pending)

**Goal:** Compare traditional image-based QA, custom graph QA, two existing-model graph QA approaches and an additional ground-truth graph reference under controlled conditions.

**Inputs:** `filtered_questions.json`, original `ground_truth_graphs.json`, generated graphs, images and split IDs.

**Run recorded in the local notebook.** `08_VQA_Experiments.ipynb` records a Colab run using `Qwen/Qwen2-VL-2B-Instruct` at revision `1860c46f12b7449d0f5b426a7474ab715342bc65`, float16 on a Tesla T4, greedy decoding and batch size 1. Its validation pilot used 200 questions (seed 42); the test run reports 6,158 questions for each of the four approaches, the ground-truth reference and an added question-only blind control. The notebook records a common subset of 2,194 questions on 216 images. The execution output says the final JSONL files, `summary.csv` and `phase8_report.md` were saved to Drive under `GQA_Project/results/vqa/p8-v1`. These remote files have not been independently checked from this repository. The notebook itself is currently untracked, so Phase 8 is run but not yet repository-integrated or reviewed/merged.

**Initial recorded test results (from the notebook output; exact match):**

| Condition | Accuracy | Mean input tokens | Input reduction vs image | Median VQA seconds |
|---|---:|---:|---:|---:|
| Image (Approach 1) | 67.782% | 317.779 | 0.000% | 0.222 |
| Custom graph (Approach 2) | 38.113% | 160.428 | 49.516% | 0.083 |
| RelTR graph (Approach 3) | 41.393% | 177.703 | 44.080% | 0.082 |
| EGTR graph (Approach 4) | 41.263% | 186.262 | 41.386% | 0.081 |
| Ground-truth graph reference | 67.928% | 264.601 | 16.734% | 0.105 |
| Question-only blind control | 35.775% | 50.816 | 84.009% | 0.072 |

These are descriptive results from the recorded notebook, not final conclusions. The blind control is an added diagnostic and is not one of the four planned approaches. On the common subset, the notebook reports 68.368%, 37.785%, 41.386%, 39.745%, 69.371% and 36.919% accuracy respectively in the same condition order. Phase 9 must interpret the large graph QA accuracy gap, account for the high blind-control score, verify output completeness and answer normalization, and analyze image-level uncertainty and cumulative graph-generation cost. Input-token reduction excludes output tokens; the notebook also reports total input-plus-output token counts.

| Approach | Input | Purpose |
|---|---|---|
| 1 | Original image + question | Traditional image-based VQA |
| 2 | Custom generated graph text + question | Proposed custom scene graph pipeline |
| 3 | External Model 1 generated graph text + question | Existing scene graph model comparison |
| 4 | External Model 2 generated graph text + question | Existing scene graph model comparison |
| Reference | Original GQA ground-truth graph text + question | Oracle graph reference (not an automatic method) |

**Steps:** choose one frozen QA model and document its exact revision and processor/token counting behavior; design a consistent concise answer prompt and generation settings; define and share the deterministic graph serialization across Approaches 2–4 and the reference; validate on a small validation subset; fix all settings; run identical test question IDs across all approaches; store predictions, raw answers, normalized answers, per-question input/output token counts, latency, cumulative tokens, graph reuse status and failure status. Never include ground-truth answers in prompts. Handle context limits consistently and record truncation. Keep the ground-truth reference separate from the four evaluated approaches.

**Recorded outputs:** the notebook writes `approach_1.jsonl`, `approach_2.jsonl`, `approach_3.jsonl`, `approach_4.jsonl`, `ground_truth_reference.jsonl`, `blind_control.jsonl`, `config.json`, `summary.csv` and `phase8_report.md` under `GQA_Project/results/vqa/p8-v1`. Verify those Drive files are present and reloadable, then review and track the notebook in the repository before marking the phase fully complete.

### Phase 9 — Performance evaluation

**Goal:** Quantify graph accuracy, VQA accuracy, execution time, token consumption and cumulative token consumption across all four approaches, with the ground-truth reference reported separately.

**Tools:** Python, pandas, NumPy, Matplotlib, appropriate metric libraries.

**Steps:** join experiment outputs by question ID; verify identical coverage and report failures; use documented GQA-compatible or explicitly defined normalized exact-match accuracy; report graph accuracy and VQA answer accuracy for every applicable approach; report per-approach token totals and means and percentage reduction relative to the traditional image baseline; compare visual and text token counts from the actual model processor (not raw character counts or placeholder count alone); separately calculate cumulative token consumption for questions grouped by image and compare graph reuse to repeated image/token processing; include graph-generation tokens/time in Approaches 2–4 when graph text is counted as input or is reprocessed, and distinguish already-generated graph reuse from fresh graph generation; compare output tokens and answer accuracy; report graph component metrics for objects, attributes and relationships where available; measure latency and peak GPU memory under comparable hardware/settings; distinguish single-question from multi-question graph reuse and image caching where supported; estimate monetary cost only with stated pricing assumptions (local inference is not an API bill); report accuracy/efficiency tradeoffs, uncertainty and limitations. Consider image-level bootstrap confidence intervals to account for multiple questions on one image.

Per-question token reduction = `(image_input_tokens - graph_input_tokens) / image_input_tokens * 100`, where the image baseline is nonzero. Negative values are possible. Report aggregate totals and per-question averages separately. For multiple questions about one image, compare cumulative tokens using the same question order or group policy across approaches. Report graph-generation cost once, per repeated question, or amortized across all questions on the image according to a clearly labeled policy. The ground-truth reference is an oracle and must be distinguished from deployable Approaches 1–4.

**Recorded outputs:** `results/evaluation/p9-v1/` contains the evaluation tables, per-question data, plots, metric definitions and configuration written by the notebook. Drive persistence is governed by the shared project setup described above.

**Recorded conclusions:** image input scored 67.8% accuracy; generated scene graphs scored 38.1–41.4%. Graph inputs used 41–50% fewer input tokens per question without caching; symmetric context caching gave an estimated 15–18% reduction on all test questions. The ground-truth graph scored 67.9%, indicating that generated graph quality limits VQA performance. The custom graph was 2.3 percentage points above the question-only blind control across all test questions, while the difference was not significant on the common subset. The hypothesis of reducing tokens while maintaining accuracy was not supported. Caching values are accounting estimates, not measured inference runs.

### Phase 10 — Research and documentation

**Goal:** Produce a reproducible academic report and assess potential novelty based on literature and measured results.

**Tools:** academic search engines (Google Scholar, arXiv, Semantic Scholar), citation manager, Markdown and report-writing tools.

**Steps:** review scene graph generation, VQA, visual token compression and structured representations; compare prior approaches; document dataset selection, architectures, experimental controls and results; report limitations including small custom subset, vocabulary restrictions, noisy/incomplete graph annotations, oracle baseline and error propagation; prepare diagrams, tables, citations, final report and presentation; update README with reproduction steps. Do not claim novelty or publication readiness without evidence.

**Proposed repository outputs:** `docs/` containing research notes, methodology, report and references; updated README and roadmap.

## 7. Shared model and data interface contracts (proposed)

Agree on these contracts before integration. All coordinates refer to the original decoded RGB image in absolute pixels, XYXY format. Preserve instance identity even if two objects have the same class. The graph serializer must not include the answer, reference question annotations or ground-truth information in generated graphs.

```python
# Conceptual inference interfaces, not implemented functions:
# detect_objects(image) -> list[object]
# predict_attributes(image, objects) -> attributes keyed by instance ID
# predict_relationships(image, objects) -> list[directed relation]
# generate_scene_graph(image) -> graph
```

Example generated graph (illustrative only, not a real prediction):

```json
{
  "image_id": "example",
  "objects": [
    {"id": "o1", "name": "person", "bbox": [10, 20, 80, 180], "score": 0.9, "attributes": []},
    {"id": "o2", "name": "shirt", "bbox": [20, 40, 70, 100], "score": 0.8, "attributes": ["white"]}
  ],
  "relationships": [
    {"subject_id": "o1", "predicate": "wearing", "target_id": "o2", "score": 0.8}
  ]
}
```

Actual outputs should retain the corresponding numeric class IDs, confidence scores for predicted attributes, and model/config identifiers where useful. A deterministic compact representation could be `o1: person; o2: white shirt; o1 wearing o2`. Decide on the final representation and validate token lengths before fixing the experimental protocol. Do not assume such a representation is shorter than visual tokens for all images.

### Existing training annotation contracts

- Object detection: split -> image ID -> `boxes`, `labels`, `object_ids` arrays of equal length.
- Attribute detection: split -> image ID -> list of records containing `object_id`, `object_class`, `bbox`, `attribute_ids`.
- Relationship detection: split -> image ID -> list of records containing `subject_id`, `subject_class`, `subject_bbox`, `target_id`, `target_class`, `target_bbox`, `relationship_id`.
- Class mappings: `object_to_id`, `attribute_to_id`, `relationship_to_id`, their inverse mappings, spatial relation configuration and frequency thresholds. Use the stored file rather than recreating IDs.

Before training, validate data types, class ranges, file presence, bbox bounds and split membership. Do not mutate canonical inputs in place.

## 8. Persistence and reproducibility rules

- Store datasets in `GQA_Project/images` and `GQA_Project/processed`. Keep original annotations intact.
- Store model checkpoints under `GQA_Project/models/<component>/`, with run-specific subdirectories for concurrent experiments. Record paths to the approved custom and external-model integration checkpoints and exact revisions.
- Store results under `GQA_Project/results/<component>/`, with run-specific subdirectories. Save results incrementally so Colab disconnections do not lose completed experiments. External-model feasibility and VQA outputs must remain separately identifiable.
- Save checkpoint state dictionaries and sufficient architecture/configuration metadata to reconstruct the model, plus optimizer/scheduler state and epoch for training resumption. Only load trusted checkpoints.
- Use a local Colab cache for training images if Drive I/O is too slow; Drive is the persistent source, not `/content` alone.
- Use the same splits and mappings in every phase. Document a hash or version of shared inputs and record exact code commit and environment for each experiment.
- Never commit private credentials, Google Drive authorization tokens, bulk images, original datasets or large model weights to GitHub. Review notebook outputs for sensitive information before committing.
- Keep the roadmap updated with actual agreed architectures, output locations, completed milestones and limitations. The current checkpoint names, schemas and future model choices in this file are proposed defaults, not confirmed implementations.

## 9. Repository and Git workflow

```text
Image-to-Scene-Graph-VQA/
├── README.md
├── PROJECT_PLAN.md
├── .gitignore
├── notebooks/
│   ├── 01_Dataset_Collection.ipynb
│   ├── 02_Dataset_Preprocessing.ipynb
│   ├── 03_External_Model_Selection.ipynb
│   ├── 04_Object_Detection.ipynb
│   ├── 05_Attribute_Detection.ipynb
│   ├── 06_Relationship_Detection.ipynb
│   ├── 07_Scene_Graph_Generation.ipynb
│   ├── 08_VQA_Experiments.ipynb
│   ├── 09_Performance_Evaluation.ipynb
│   └── ... future phase notebooks
├── src/                         # Proposed reusable code as models mature
├── configs/                     # Proposed versioned configurations
└── docs/                        # Proposed research documentation
```

The repository is private. Accept the owner's collaborator invitation before cloning:

```bash
git clone https://github.com/Fayaz2010/Image-to-Scene-Graph-VQA.git
cd Image-to-Scene-Graph-VQA
git switch main
git pull origin main
git config user.name
git config user.email
```

Create an appropriate branch (example for Phase 5):

```bash
git switch -c phase-5-attribute-detection
```

Develop in Colab, save persistent data/results to Drive, download the notebook to the repository's `notebooks/` directory and stage only intended source/documentation files. Review changes and author identity, commit, push and create a pull request into main. If a branch already exists, coordinate with its contributor rather than creating conflicting work.

```bash
git add notebooks/05_Attribute_Detection.ipynb
git status
git commit -m "Implement Phase 5 attribute detection"
git push -u origin phase-5-attribute-detection
```

## 10. Definition of completion

A phase is complete when its notebook runs from a fresh runtime using documented prerequisites, expected files exist in persistent storage and are reloadable, validation checks pass, relevant results and limitations are recorded, and code has been reviewed and merged. A successful training run alone does not establish research success. The final project must compare traditional image VQA, the custom scene graph approach and both existing-model approaches fairly, while reporting the ground-truth graph as a separate oracle reference and actual measured tradeoffs even if the hypothesis is not supported.
