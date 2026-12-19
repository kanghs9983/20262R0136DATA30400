# Historical model source and dependency trace

This directory preserves the original research implementations. Start at the repository root for the portable execution commands. The historical scripts depend on the original experiment workspace, intermediate arrays and run-specific hash checks. Some include original deadline guards. They are source evidence, not a clean-room training launcher.

## How the score was made

1. `main.py`, `neural.py`, `local_postings.py`, `bert_layout.py` and `e5_v1_index.py` document text preprocessing, sparse / dense encoders and the product-group split. The early baselines are comparisons.
2. `official_local_index.py`, `official_joint_panels.py`, `official_memory.py` where applicable, `release_clock.score_market` and `choice_fusion.merge/design/train` describe catalog, two reference and broad nominations, deduplication, censoring and the listwise model.
3. `official_401_features.py`, `official_401_terms.py`, `official_401_panels.process`, `export_v522.py` and `export_v571.block` trace subsequent score panels and protected slate updates.
4. `export_v649.release` runs origin, panel, calendar and duel. `official_649_market.raw/modify/price` uses `cold_neighborhood.correction` and `outside_pressure.clear` before projecting the two slate branches through `conserve_reference_set.restrict`. The latter protects earlier reference-backed entries.
5. `seller_reader.train/encode`, `donor_reader.setup/embed`, `leaf384_data.extended/build`, `leaf384_train.objective/run` and `leaf384_score.py` implement the 144-token training, 384-token same-leaf adaptation, and catalog encoding. `leaf384_new.build` filters pseudo labels. `leaf384_head.train` fits real and expanded projections.
6. `leaf384_export.load_heads/gallery`, `donor_contrast.measure`, `leaf384_submission.inputs/buyer_vectors/predict` and `leaf384_v649.menus/decide` produce the mean variant, index 1 in the official inference cache. `report_materials/analysis_scripts/export_local_replay.py` extracts the small replay asset after checking the actual official decisions.

## Scope

`imports.csv` records the static local Python import closure of 23 entry modules including function-local imports. Each support module has an explicit parent. An import dependency is not proof that every branch of that file ran during the official experiment. The two additional replay scripts are stored separately. Original source hashes and the normalized snapshot hashes differ where line endings, trailing whitespace or hard-coded numeric cache roots were normalized. The original binary checkpoints and the training scripts' source hashes refer to the source workstation. The source snapshot has no raw dataset or credentials. Keep the original dataset outside Git.
