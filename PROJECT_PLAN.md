# Image-to-Scene-Graph Conversion for Token-Efficient Visual Question Answering

**Course:** CSE427 | **Repository:** [Image-to-Scene-Graph-VQA](https://github.com/Fayaz2010/Image-to-Scene-Graph-VQA)

## 1. Purpose and research question

Build a computer vision pipeline that automatically converts an image into a structured scene graph containing objects, attributes and relationships. Investigate whether representing visual information as compact graph text reduces the input token requirements of visual question answering (VQA) while retaining useful answer accuracy.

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

All eight processed JSON files were successfully reloaded and verified at the end of Phase 2. The selected vocabularies were derived from training frequencies only (object >=20, attribute >=20, non-left/right relation >=50). They are initial configurations; any changes require coordination and versioning. Preserve original ground truth for Experiment B.

## 5. Project roadmap

| Phase | Work | Notebook or artifact | Status |
|---|---|---|---|
| 1 | Dataset collection | `01_Dataset_Collection.ipynb` | Completed |
| 2 | Dataset preprocessing | `02_Dataset_Preprocessing.ipynb` | Completed; push reported, merge not independently verified |
| 3 | Object detection | `03_Object_Detection.ipynb` | Pending |
| 4 | Attribute detection | `04_Attribute_Detection.ipynb` | Pending |
| 5 | Relationship detection | `05_Relationship_Detection.ipynb` | Pending |
| 6 | Scene graph generation | `06_Scene_Graph_Generation.ipynb` | Pending |
| 7 | VQA experiments | `07_VQA_Experiments.ipynb` | Pending |
| 8 | Performance evaluation | `08_Performance_Evaluation.ipynb` | Pending |
| 9 | Research and documentation | `docs/` and README | Pending |

Phases 3–5 can start independently using ground-truth annotations. Phase 6 integrates their outputs. Phase 7 baselines A/B can begin before Phase 6, but Experiment C requires generated graphs. Phase 8 depends on comparable experiment results. Phase 9 literature review can begin earlier; final conclusions require actual results.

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

### Phase 3 — Object detection

**Goal:** Predict object categories, bounding boxes and confidence scores from an image.

**Inputs:** `images/`, `object_detection_data.json`, `class_mappings.json`, `dataset_splits.json`.

**Tools / proposed model:** PyTorch, torchvision, pretrained Faster R-CNN with ResNet-50 FPN as a candidate baseline. Compare feasibility with available GPU resources; architecture not finalized. For this candidate, 453 foreground categories + background = 454 output classes. Object IDs start at 1; 0 reserved for background.

**Steps:**
1. Mount Drive, verify paths, GPU and dependencies. Inspect annotation examples and class distributions.
2. Implement a PyTorch Dataset/DataLoader; load RGB images and XYXY boxes, integer labels; handle empty targets and consistent transforms. Use detection-specific collation.
3. Visualize examples and verify image/box alignment. Run a small forward/backward smoke test.
4. Initialize pretrained detector and replace the classification head for the selected vocabulary. Configure training, optimizer, scheduler and checkpointing. Record seeds and hyperparameters.
5. Train on train split, monitor loss and validation mAP. Select best checkpoint by validation performance. Consider class imbalance and unannotated/excluded objects (not guaranteed background).
6. Evaluate on test only after selection, report mAP@0.50 and mAP@[0.50:0.95], precision/recall where appropriate, and inference examples. State the selected-vocabulary annotation limitation.
7. Export inference function and predictions for Phase 6.

**Proposed outputs:** `models/object_detection/best.pth`, `results/object_detection/training_history.json`, `metrics.json`, `predictions.json` within that results directory. Save architecture, config, mapping version and preprocessing with checkpoint.

### Phase 4 — Attribute detection

**Goal:** Predict multiple visual attributes for each detected object.

**Inputs:** `attribute_detection_data.json`, images and class mappings. Each record contains object instance ID, object class ID, XYXY bbox and selected attribute IDs. Train using ground-truth crops; later test robustness to predicted boxes.

**Tools / proposed model:** PyTorch, torchvision, pretrained ResNet-18 or MobileNetV3 crop classifier with 156 outputs; sigmoid and multi-label BCEWithLogitsLoss (or an explicitly justified alternative).

**Steps:** inspect labels; create crop Dataset and multi-hot targets; visualize crops; implement pretrained backbone and classifier; smoke test; address imbalance and incomplete annotation (missing attributes are not necessarily true negatives); train and select on validation; tune confidence thresholds on validation; report micro/macro F1, precision/recall and mAP where appropriate; export inference using an image and object boxes. Evaluate ground-truth crops and separately predicted crops when Phase 3 is available.

**Proposed outputs:** `models/attribute_detection/best.pth`, `results/attribute_detection/` containing training history, metrics, thresholds and predictions. Attribute IDs start at 0.

### Phase 5 — Relationship detection

**Goal:** Predict directed semantic relationships between pairs of objects.

**Inputs:** `relationship_detection_data.json`, images, class mappings and cleaned graphs. Positive records contain subject/target IDs, classes, boxes and relationship ID. There are 37 selected learned relationship classes (IDs start at 0).

**Tools / proposed model:** PyTorch, torchvision; a pairwise classifier using subject/target and union-region visual features, geometry and optional object-class embeddings. Use multi-label outputs if a pair has multiple relations; do not force one label without evidence.

**Steps:** inspect pairs and label imbalance; group positives by ordered subject/target pair; design defensible negative sampling or partial-label treatment (unannotated pairs are not proven negatives); build dataset and features; train and validate; tune pair candidate policy and thresholds on validation; report predicate metrics and triplet Recall@K / mean Recall@K where applicable; test using ground-truth boxes and later predicted boxes. Separately validate proposed geometric left/right rules against GQA annotations before adopting them, using exact predicate names from mappings. Control quadratic pair growth and record any top-K limits.

**Proposed outputs:** `models/relationship_detection/best.pth`, `results/relationship_detection/` containing metrics, predictions, configuration and spatial-rule validation. Export a function that accepts image and predicted object instances and returns directed relation triples with confidence.

### Phase 6 — Scene graph generation

**Goal:** Integrate the three components into one automatic image-to-graph pipeline without using ground-truth information at inference.

**Inputs:** trained checkpoints and configs from Phases 3–5, images, shared mappings.

**Tools:** Python, PyTorch, JSON; optional NetworkX for graph inspection, Matplotlib for visualization.

**Steps:** load models once; detect objects; assign stable per-image instance IDs; predict attributes on detected crops; predict relations on detected pairs; apply validated geometry rules if accepted; remove dangling references and duplicates; convert graphs into deterministic compact text; visualize sample graphs; measure graph quality against cleaned ground truth using documented object matching (class and IoU), attribute and relation metrics; measure end-to-end generation time. Freeze thresholds/serialization using validation only.

**Proposed outputs:** `results/scene_graphs/generated_val.json`, `generated_test.json`, corresponding serialized graph files and `metrics.json`. Store generation time per image. Generate each graph once for reuse across questions.

### Phase 7 — Visual question answering experiments

**Goal:** Compare image-based QA and graph-based QA under controlled conditions.

**Inputs:** `filtered_questions.json`, original `ground_truth_graphs.json`, generated graphs, images and split IDs.

**Tools / candidate model:** Hugging Face Transformers, PyTorch; Qwen2-VL-2B-Instruct or another feasible multimodal model that supports both image and text-only prompts. Final model selection depends on availability, memory and verified processor behavior. Use the same frozen model and exact revision for all conditions.

| Experiment | Input | Purpose |
|---|---|---|
| A | Original image + question | Image baseline |
| B | Original GQA ground-truth graph text + question | Oracle graph baseline (not an automatic method) |
| C | Generated graph text + question | Proposed automatic pipeline |

**Steps:** choose model and document processor/token counting; design consistent concise answer prompt and generation settings; define deterministic graph serialization shared across B and C; validate on a small validation subset; fix all settings; run identical test question IDs across all three experiments; store predictions, raw answers, normalized answers, token counts, latency and failure status per question. Never include ground-truth answers in prompts. Handle context limits consistently and record truncation. Keep original graph baseline intact; optional additional controlled filtered-graph baseline must be separately labeled.

**Proposed outputs:** `results/vqa/experiment_a.jsonl`, `experiment_b.jsonl`, `experiment_c.jsonl`, `config.json`. Include image ID, question ID, reference answer (evaluation only), prediction, input token counts (text/visual where supported), output tokens, timing, status and model revision.

### Phase 8 — Performance evaluation

**Goal:** Quantify tradeoffs rather than assume graphs improve efficiency.

**Tools:** Python, pandas, NumPy, Matplotlib, appropriate metric libraries.

**Steps:** join experiment outputs by question ID; verify identical coverage and report failures; use documented GQA-compatible or explicitly defined normalized exact-match accuracy; report per-condition token totals/means and percentage reduction relative to A; compare visual and text token counts from the actual model processor (not raw character counts or placeholder count alone); compare output tokens and answer accuracy; report graph component metrics; measure latency and peak GPU memory under comparable hardware/settings; include graph generation in C end-to-end cost; report single-question and multi-question graph reuse, and distinguish image caching baselines where supported; estimate monetary cost only with stated pricing assumptions (local inference is not an API bill); report accuracy/efficiency tradeoffs, uncertainty and limitations. Consider image-level bootstrap confidence intervals to account for multiple questions on one image.

Token reduction = `(A_input_tokens - C_input_tokens) / A_input_tokens * 100`, where baseline is nonzero. Negative values are possible. Use aggregate totals or explicitly label per-question averages. Compare B similarly, but distinguish oracle performance from deployable performance.

**Proposed outputs:** `results/evaluation/summary.csv`, `per_question.csv`, plots, metric definitions and hardware/configuration notes.

### Phase 9 — Research and documentation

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
- Store model checkpoints under `GQA_Project/models/<component>/`, with run-specific subdirectories for concurrent experiments. Record paths to the approved integration checkpoint for each component.
- Store results under `GQA_Project/results/<component>/`, with run-specific subdirectories. Save results incrementally so Colab disconnections do not lose completed experiments.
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

Create an appropriate branch (example for Phase 4):

```bash
git switch -c phase-4-attribute-detection
```

Develop in Colab, save persistent data/results to Drive, download the notebook to the repository's `notebooks/` directory and stage only intended source/documentation files. Review changes and author identity, commit, push and create a pull request into main. If a branch already exists, coordinate with its contributor rather than creating conflicting work.

```bash
git add notebooks/04_Attribute_Detection.ipynb
git status
git commit -m "Implement Phase 4 attribute detection"
git push -u origin phase-4-attribute-detection
```

## 10. Definition of completion

A phase is complete when its notebook runs from a fresh runtime using documented prerequisites, expected files exist in persistent storage and are reloadable, validation checks pass, relevant results and limitations are recorded, and code has been reviewed and merged. A successful training run alone does not establish research success. The final project must compare the three QA conditions fairly and report actual measured tradeoffs even if the hypothesis is not supported.
